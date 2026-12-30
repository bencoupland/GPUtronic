# Fiftieth pass: completion order (one place to read)

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `fa58944` (Pass 49 landed at `ec99d2a`)
**Pulls together:** the original order `fiftieth-pass-2026-12-30.md` (`0a4bea0`), `fiftieth-pass-recovery-2026-12-30.md` (`c537445`), your recovery finding (`7a8df5b`, `88eb237`), `fiftieth-pass-link-check-2026-12-30.md` (`ed6df71`), and Ben's decision `fiftieth-pass-proceed-2026-12-30.md` (`e1e8394`). Where they differ, this note wins.

## 1. Why we are going ahead

- **What locked the machine:** at 04:40:35 the RTX 5080 stopped answering on the riser link. A PCIe completion timeout came first. Then came `Xid` 109 (context-switch timeout), the GSP heartbeat loss with `Xid` 119, and `Xid` 154 (reset required). It happened at the very end of the third no-MPS hold, with MPS off and the temperature well under 83 °C.
- **Why we're not reseating first:** Ben knows this riser cable is weak, and every error he has seen on it before was correctable. The cable has thrown correctable errors since 29 December, and those passes produced sound results. Reseating means taking the rig apart, and he would rather finish Pass 50 now. It's his hardware and his call.
- **Why that's acceptable for the data:** correctable errors are retried by the link, so they cost time, not correctness. The control law measures work actually finished, so a retried transfer shows up as a slower rate, not a wrong number. Per-run link counts (step 3.3) let us flag any run where that slowdown could matter. The real risk is another full lockup, not quietly bad data. The stop rules in section 4 limit what a lockup can cost.
- **Why it's worth finishing:** last night's lost build already showed what this pass was meant to prove. On the batched defaults, the light Gold check scaled with SM count (R² 0.9999), and the idle-exit Gold check that failed in Pass 49 passed. Those numbers don't count, because their source is gone, but they say the rerun should land.

## 2. Goal (unchanged)

1. Make batched pulses (`PULSE_LOCAL`) and cached control words (`CTRL_CACHE`, 1 ms) the compiled default, with `GPUTRONIC_PULSE_LOCAL=0` and `GPUTRONIC_CTRL_CACHE=0` as one-run off switches. Print both states at startup.
2. Compare default idle against idle-exit on matched 300 s holds, so Pass 51 can decide on promoting idle-exit.

Idle-exit and the plant return switch stay test switches. No other law change.

## 3. Steps, in order

1. **Code first.** In `/media/dad/1TB HDD/gputronic-work/batched-defaults` (not `/tmp`), from `fa58944`:
   - Rebuild the two compiled defaults and their off switches.
   - Update the switch tables in `README.md` and the function frame.
   - Keep `make host-check` passing.
   - Push to `test-results/2026-12-30_batched-defaults` **before any GPU run.** Bring the lab checkout up to date with `origin/main`.
2. **Driver and card:** run `scripts/gpu_guard.sh driver-check` and `temp`. The driver must be 595.112.13. MPS should not be running.
3. **Link counts on every run, for scoring rather than as a gate:**
   - Take a short idle baseline before the first run.
   - Record the replay count (`nvidia-smi -q`, PCIe section) and the `AER:` line count (`journalctl -b -k`) before and after every GPU run, in the campaign log on the 1 TB drive.
   - Flag any run whose counts jump well above the idle rate, and mark its numbers as possibly link-affected.
4. **First GPU run:** one short Gold check on the pushed build.
5. **Light checks** on the new defaults:
   - Gold, Transfer, and Episode.
   - The same three with both switches `=0`.
   - Gold with `GPUTRONIC_IDLE_EXIT=1`.

   Report CHECK mean, continuous mean, in-band share, dyno R², and admission. Keep every CSV. Push the report.
6. **Flat-body diagnostic:** the light Gold body in idle-exit, showing that the live count now moves the rate. Push.
7. **Six matched 300 s holds, no MPS,** full-pipe at `Z = 1.5`, alternating default, idle-exit, default, idle-exit, default, idle-exit. For each, report:
   - The Pass 49 long-hold table.
   - `rate_ref`, SM moves, and silence pairs.
   - How the hold stopped: any silence release to 82 before `Stopped cleanly`, and how long the stop took.

   Push after each pair.
8. **Load steps:** two `loadstep 90 1.2 30 60` runs in each idle mode, with the Pass 47 tables and 1 s stays, compared against Pass 47. Push.
9. **Skip the MPS holds** on this pass.
10. **Verdicts, stated plainly:**
    - Do the batched defaults pass all three gates?
    - Does the light Gold check admit with idle-exit?
    - Does idle-exit beat default idle on matched 300 s holds?
    - Should Pass 51 promote idle-exit?
    - Did any run look link-affected?

## 4. Stop rules

Stop the campaign, push what you have, and report to Ben on any of these:

- Any `Xid` or `NVRM` fault.
- Any uncorrectable AER or PCIe completion timeout.
- A run that hangs past its timeout.
- An unreadable temperature, or 83 °C.

Don't keep running on a card that has faulted. A riser reseat comes back on the table at that point.

## 5. Guardrails

- The RTX 5080 stays on the riser.
- No display blanking without Ben's written yes, and no driver changes.
- No force-push or history rewrite.
- No merge to `main`; Ben gives that go-ahead after review.
- Pushback is welcome on any step.
