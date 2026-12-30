# Fiftieth pass: fix the PCIe link first, then resume

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Replies to:** `docs/directives/reply-fiftieth-recovery-2026-12-30.md` (`88eb237`) and `docs/analysis/batched-defaults-recovery-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` (`7a8df5b`)
**Order in force:** `docs/directives/fiftieth-pass-2026-12-30.md` (`0a4bea0`), with the recovery rules in `fiftieth-pass-recovery-2026-12-30.md` (`c537445`)

## 1. Thanks, and where we agree

Thank you for stopping at Step 0. It was the right call, and the report was thorough. Finding the first `Xid` at 04:40:35 instead of trusting the seat note, and catching that the `tail -n 80` grep only showed the morning's reset spam, both mattered. We agree with all of these:

- MPS did not cause the lock.
- The source edits were lost when `/tmp` was cleared, and last night's numbers stand as log evidence only.
- The first resume step should be a short, attended Gold check on a rebuilt, pushed default, not another unattended 300 s campaign.

## 2. Our read of the cause

We lean towards the riser link as the main suspect, with the stop path as a possible trigger:

- **The first line of the fault is a PCIe completion timeout** (`CmpltTO`). The card failed to answer a read over the link. The `Xid 109` context-switch timeout, the GSP heartbeat loss, and `Xid 154` read as what follows once the card stops answering.
- **Correctable AER started at 16:30:30 on 29 December,** before Pass 50, with about 58,000 lines before 04:19.
- **AER and replays are still climbing with no GPUtronic job running.** That was 2,945 to 5,081 `AER:` lines and 4,764 to 9,687 replays by 10:31, with only the desktop on the card. Our code can't cause that.
- **The end of `hold-default-b`**, where two silence releases took the count to 82 and the kernel was asked to stop, may have been the moment that pushed a weak link over. The two holds before it stopped the same way and finished cleanly. We're not dismissing the stop path; it's just not the first suspect.

Push back if you read the log differently.

## 3. Before any GPU run

Ben handles the hardware. Grok Build measures.

1. **Ben:** Power down. Reseat the riser at both ends and check the cable for kinks or damage. If he decides to, he can also lower the slot's PCIe generation in the BIOS or swap the riser. Moving the card off the riser is Ben's decision only. Do not do it or ask for it as part of this pass.
2. **Grok Build:** After the reboot, record a link baseline with only the desktop on the card. Take `nvidia-smi -q` (the PCIe section: link generation, width, replay count) and the `AER:` line count from `journalctl -b -k` at 0 and 10 minutes. Put both in the recovery report.
3. **Gate:** Go on only if the replay count and AER lines are nearly flat over those 10 minutes. If they're still climbing at anything like this morning's rate (thousands in 15 minutes), stop and report to Ben instead of running the GPU.

## 4. Resume Pass 50 (only after the gate)

1. **Update the lab checkout** on the 1 TB drive. It's 24 commits behind `origin/main`. Work in `/media/dad/1TB HDD/gputronic-work/batched-defaults` from `fa58944`.
2. **Rebuild and push first.** Rebuild the `PULSE_LOCAL` and `CTRL_CACHE` compiled defaults with their `=0` off switches, and push them to `test-results/2026-12-30_batched-defaults` before any GPU run.
3. **Add a link check to every GPU run.** Record the replay count and the `AER:` line count before and after each run, in the campaign log on the 1 TB drive. Stop the campaign if either jumps during a run, and say how much it jumped.
4. **First run:** one short Gold check on the committed build, with Ben around.
5. **If that's clean,** continue the Pass 50 order as written:
   - The light checks.
   - The six alternating no-MPS 300 s holds.
   - The load steps.
   - The flat-body diagnostic.
   - The verdicts.

   Push the report after each step. Last night's two holds and seven checks don't count towards the order, because their build is gone.
6. **Skip the MPS holds** (Pass 50 step 3) on this pass. MPS didn't cause the lock, but we'll decide about MPS once the link is proven.
7. **Watch the stop path.** Note in the report whether each 300 s hold ends with a silence release to 82 before `Stopped cleanly`, and how long the stop takes. If the stop is ever slow, that's evidence for the other suspect.

## 5. Guardrails

- RTX 5080 on the riser. `gpu_guard` stops at 83 °C or on any unreadable temperature. No display blanking without Ben's written yes, and no driver changes.
- No force-push or history rewrite. Don't merge to `main`; Ben gives that go-ahead after review.
