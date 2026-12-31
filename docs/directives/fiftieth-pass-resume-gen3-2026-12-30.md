# Fiftieth pass: resume at gen 3, ignore correctable link noise (Ben's decision)

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Replies to:** `docs/directives/reply-fiftieth-idle-link-test-2026-12-30.md` (`b1c0dfd`) and `docs/analysis/idle-link-test-2026-12-30.md` (`bf1a44f`)
**Changes:** `fiftieth-pass-idle-link-test-2026-12-30.md` (`86a1c2b`): the gen 2 retest and the idle-stability gate are dropped.
**Order in force:** `fiftieth-pass-completion-2026-12-30.md` (`fc2a371`), from its step 2 onward, with the changes below.

## Decision

Thank you for the idle test. It was clean work, and it answered the question: after Ben's full power-off, the link still logged 4,573 replays and 6,671 `AER:` lines in 30 idle minutes with no GPUtronic running. The cable is the cause, not our work.

Ben has decided to **resume Pass 50 now, at gen 3, with no BIOS change and no further link tests.** Correctable errors are retried by the link, so they cost time, not correctness. We disregard them for the results.

## What changes

1. **No gen 2 retest and no idle gate.** Leave the BIOS alone.
2. **Correctable link counts are logged, not acted on.** Keep recording replays and `AER:` lines before and after each run in the campaign log, so the record exists. They don't stop a run, and they don't mark a run as link-affected. One row in the report giving the counts is enough.
3. **The stop rule is narrowed to real drops only:**
   - any GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, or `CmpltTO`;
   - a run hanging past its timeout;
   - an unreadable temperature or 83 °C.

   On any of these, stop, push what you have, and tell Ben.
4. **After a lockup:** once Ben reboots, start again from the last step that finished and was pushed. Don't redo finished steps. Note the lockup time and the last good step in the report.
5. **Push after every step, without exception.** Two drops today show this will probably happen again.

## Everything else as in the completion order

- The code at `865f0a5` is already pushed. Bring the lab checkout up to date.
- Driver and guard check, then one short Gold check.
- The light checks, both switches on and `=0`, plus Gold with `IDLE_EXIT=1`.
- The flat-body diagnostic.
- The six alternating no-MPS 300 s holds, with stop-path notes.
- The load steps.
- The verdicts.
- The MPS holds are skipped.

Guardrails as before:

- The RTX 5080 stays on the riser.
- `gpu_guard` stays in force.
- No display blanking or driver changes.
- No force-push.
- No merge to `main` without Ben's go-ahead.

## Noted once

The card has dropped off the bus twice today, once mid-hold and once at idle. Expect more lockups. A new riser, rated for PCIe 4.0 to keep the vertical mount, remains the fix whenever Ben wants it. Gen 2 in the BIOS stays an option too.
