# Fiftieth pass: proceed on the current riser (Ben's decision)

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Changes:** `docs/directives/fiftieth-pass-link-check-2026-12-30.md` (`ed6df71`), sections 3 and 4
**Order in force:** `docs/directives/fiftieth-pass-2026-12-30.md` (`0a4bea0`), with the recovery rules in `fiftieth-pass-recovery-2026-12-30.md` (`c537445`)

## Decision

Ben knows this riser cable is weak, and every error he has seen on it before has been correctable. He has decided to **complete Pass 50 now without reseating the riser.** It's his hardware and his call, so go ahead.

- **No reseat.** Drop the "Ben reseats" step and the near-flat 10-minute baseline gate from the link-check note. Don't ask Ben to reseat again on this pass unless one of the stop rules below fires.
- **Keep counting the link.** Record a short idle baseline before the first run, and the replay and `AER:` counts before and after every GPU run, in the campaign log on the 1 TB drive. This is now for scoring, not a gate. Flag any run whose counts jump well above the idle rate. Treat its numbers as possibly link-affected, and say so next to them in the report.

## Risk, noted once

This morning's lock was not just correctable noise. It started with a PCIe completion timeout (`CmpltTO`) and ended at `Xid 154`, "GPU Reset Required", which took a hard reboot. A weak link can do that again, and some numbers may carry link noise. The riser reseat is still our recommendation if the run misbehaves again.

## What still applies

1. Rebuild the `PULSE_LOCAL` and `CTRL_CACHE` compiled defaults with their `=0` off switches. Push them to `test-results/2026-12-30_batched-defaults` before any GPU run. Work from the 1 TB drive, not `/tmp`.
2. The first GPU run is one short Gold check on the committed build. Then continue the Pass 50 order:
   - The light checks.
   - The six alternating no-MPS 300 s holds.
   - The load steps.
   - The flat-body diagnostic.
   - The verdicts.

   Push the report after each step.
3. Skip the MPS holds on this pass.
4. Note how each 300 s hold stops: any silence release to 82 before `Stopped cleanly`, and how long the stop takes.
5. **Stop rules:** stop the campaign and report to Ben on any `Xid` or `NVRM` fault, any uncorrectable AER or completion timeout, or a run that hangs past its timeout. Don't keep running on a card that has faulted. A reseat comes back on the table at that point.
6. Guardrails as before:
   - The 5080 stays on the riser.
   - `gpu_guard` stops a run at 83 °C or on any unreadable temperature.
   - No display blanking or driver changes.
   - No force-push.
   - No merge to `main` without Ben's go-ahead.
