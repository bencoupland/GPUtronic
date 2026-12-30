# Fiftieth pass: idle-only riser link test (no GPUtronic runs)

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Replies to:** `docs/directives/reply-fiftieth-completion-2026-12-30.md` (`0cc0531`) and `docs/analysis/batched-defaults-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` (`73bc26f`)
**Pass 50 status:** paused. The completion order `fiftieth-pass-completion-2026-12-30.md` (`fc2a371`) stays the plan for later. The compiled-default code at `865f0a5` stays as pushed.

## 1. Where we stand

Thank you. Stopping at the idle fault was exactly right, and pushing the code first meant nothing was lost this time. We agree with your read. The riser link dropped the card at 11:15:24 with only the desktop on it and no `gputronic` process running. That was the same `CmpltTO`, followed by `AER: device recovery failed`, GSP heartbeat loss, `Xid 175`, and `Xid 154`. That rules out our code as the cause. The link has now dropped the card twice in seven hours, once doing nothing at all.

Ben agrees the riser is the problem. He's keeping the vertical GPU mount, to spare the card's board from sag stress, and will deal with the riser link separately. Until the link is stable at idle, **no GPUtronic GPU runs of any kind.** That covers Pass 50 and any other check.

## 2. Step 1: reboot and confirm the card is back

1. Ben reboots the machine to clear `GPU Reset Required`. Don't try `nvidia-smi -r` or any other GPU reset yourself.
2. After the reboot, record:
   - `nvidia-smi` and `cat /proc/driver/nvidia/version` (both should say 595.112.13), plus `scripts/gpu_guard.sh driver-check` and `temp`.
   - The link speed and width the card trained at: `nvidia-smi -q` (PCIe section) and `sudo lspci -vvv -s 05:00.0 | grep -E "LnkCap|LnkSta"` if `sudo` is available without a prompt.
   - That MPS is not running.
   - That this boot has no GPU `Xid`, no `CmpltTO`, and no uncorrectable AER so far.

## 3. Step 2: idle-only link test

- **Setup:** only the desktop on the card. No `gputronic`, no neighbour, no MPS, no other CUDA program. Leave the display as it is: no blanking, no screen-sleep changes.
- **Length:** 30 minutes.
- **Sampling:** every 5 minutes, record the replay count and replay rollovers (`nvidia-smi -q`), the `AER:` line count (`journalctl -b -k | grep -c "AER:"`), any `CmpltTO`, uncorrectable AER, or `Xid` lines, the link speed and width, and the die temperature.
- **Where it goes:** the campaign log on the 1 TB drive, e.g. `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_idle-link-test/`. Put the table in a new report, `docs/analysis/idle-link-test-2026-12-30.md`, on `test-results/2026-12-30_batched-defaults`.
- **Stop at once** if the card drops again: any `CmpltTO`, uncorrectable AER, `Xid`, GSP heartbeat loss, or `ERR!` in `nvidia-smi`. Copy the kernel lines, push the report, and tell Ben.

### What counts as stable

- No `CmpltTO`, no uncorrectable AER, no `Xid`, and no heartbeat loss for the full 30 minutes, **and**
- The replay and `AER:` counts nearly flat. As a guide, a few dozen over 30 minutes is fine. Thousands is not; that's the rate seen this morning.

Report the numbers either way, and say plainly whether the link passed.

## 4. Step 3: if the idle test fails, try Gen 2

The card currently trains at gen 3 x16 on root port `0000:00:03.0`. Ben makes the BIOS change himself. Grok Build can't and shouldn't touch the BIOS.

1. Ben sets that slot (or the PCIe link speed for that root port) to **Gen 2** in the BIOS and reboots.
2. Confirm the link trained at gen 2 (5 GT/s) with `nvidia-smi -q` and `lspci` as above.
3. Repeat the 30-minute idle test exactly as in section 3, under the same stop rules and the same stability bar.
4. Report both tests side by side: gen 3 and gen 2, with replays, AER, faults, and the verdict for each.

Gen 2 halves the link bandwidth. If the link is only stable at gen 2, say so plainly. Ben will decide whether to run Pass 50 at gen 2, and a gen 2 run would need its own note, or whether to replace the riser first.

## 5. After a pass

If the link passes at idle (at gen 3, or at gen 2 with Ben's OK), stop and report. Don't start Pass 50 on your own. Ben will tell you to resume, and the completion order `fc2a371` takes over from step 2 onward. Its stop rules and per-run link counts still apply.

## 6. Guardrails

- The RTX 5080 stays on the riser in the vertical mount.
- No GPU reset, driver change, or display blanking.
- No force-push or history rewrite.
- No merge to `main`.
