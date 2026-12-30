# Fiftieth pass, recovery and resume (not a fifty-first pass)

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Order in force:** `docs/directives/fiftieth-pass-2026-12-30.md` (`0a4bea0`), unchanged. This note only says how to recover from the lockup and pick that pass back up.
**Base:** `main` at `fa58944` (Pass 49 landed at `ec99d2a`).

## 1. What happened

Ben came back to find the GPUtronic machine fully locked up. The mouse, the panel clock, and the `Ctrl+Alt+F3` text console were all frozen, with the clock stuck at **04:40** local time. That's about 30 minutes after the Pass 50 directive was pushed (04:10). He had to hard-reboot it. Nothing from Pass 50 reached GitHub: there's no results branch, and `main` and `controller-fixes` are unchanged. We don't know yet whether the GPU, MPS, the driver, or something else caused it. None of this is a criticism of the work. We just need to know what happened before we spend another few hours on the card.

## 2. Step 0: find the cause (before any GPU run)

Put everything in a new report, `docs/analysis/batched-defaults-recovery-2026-12-30.md`.

1. **Kernel log from the frozen boot:**
   - `journalctl -b -1 -k | grep -iE "nvrm|xid|hung|watchdog|oops|mce|soft lockup|rcu" | tail -n 80`
   - `journalctl -b -1 | tail -n 120`

   Quote any `Xid`, `NVRM`, hung-task, lockup, or machine-check line in full, with its timestamp. If the log stops before 04:40 with nothing unusual, say so.
2. **The driver and the card now:** `nvidia-smi` and `cat /proc/driver/nvidia/version` should both report `595.112.13`. Also run `scripts/gpu_guard.sh driver-check` and `scripts/gpu_guard.sh temp`. If the driver doesn't match, stop and tell Ben. Don't fix it yourself.
3. **MPS:** `pgrep -a nvidia-cuda-mps` should print nothing after the reboot. Also look for leftover pipe or log directories from the last run, such as `/tmp/gputronic-*-mps`. `/tmp` was most likely wiped by the reboot, so say what's there.
4. **Where the run got to:** List the newest folder under `/media/dad/1TB HDD/GPUtronic-logs/` and the files in it with their times. Say which step of the Pass 50 order was running at 04:40, which command it was, whether MPS was up, and the last temperature, power, and SM-clock samples the logger wrote. Copy the last 40 lines of whatever log was being written.

## 3. Step 1: is the code intact?

The Pass 49 worktree was under `/tmp`, and a reboot clears `/tmp`. If the Pass 50 worktree was there too, its uncommitted edits are gone, though the main clone is safe.

1. In the main clone, run and paste the output of:
   - `git worktree list`
   - `git worktree prune -n`
   - `git fsck --no-dangling`
   - `git status`
   - `git stash list`
   - `git branch -a --sort=-committerdate | head -n 10`
   - `git log --oneline -5 --all`
2. `git fetch origin` and confirm the clone matches GitHub: `main` = `fa58944`, `controller-fixes` = `0a4bea0`.
3. If any Pass 50 code survived (a local branch, a commit, or a stash), say exactly what it contains. Reuse it only if `git fsck` is clean and the diff reads as complete. Otherwise start fresh from `main` at `fa58944`. Don't try to rebuild lost edits from memory.

## 4. Step 2: resume Pass 50, safely

1. **Commit and push the code change before any GPU run.** That means `PULSE_LOCAL` and `CTRL_CACHE` compiled on by default, with `=0` off switches. Push it to `test-results/2026-12-30_batched-defaults` (or the name you already used, if it survived). Put the worktree on the 1 TB drive or in your home directory, not under `/tmp`.
2. **Push the report after each numbered measurement step** of the Pass 50 order finishes, even if the report is partial. A lockup should never again cost more than one step.
3. **Run the light checks and the no-MPS matched holds first** (Pass 50 steps 1, 2, 4, and 5). They don't need MPS.
4. **If Step 0 points at MPS,** or the freeze happened with MPS up, skip Pass 50 step 3 (the MPS holds) for now and say why. We'll decide separately whether MPS is worth another try. If Step 0 points at the GPU itself (an `Xid` or `NVRM` fault), stop after Step 0 and report before running anything else.
5. **Keep the temperature logger running for every run**, and keep its file on the 1 TB drive so it survives a reboot.
6. **Everything else stays exactly as in the Pass 50 order:**
   - The matched alternating holds and load steps.
   - The plain verdicts at the end.
   - All guardrails: the 5080 on the riser, `gpu_guard` stopping at 83 °C or on any unreadable temperature, no display blanking, no driver changes, no force-push, and no merge to `main` without Ben's go-ahead.

## 5. Pushback welcome

If the logs show something we haven't thought of, tell us and adjust the order. If you think a step should be cut to lower the risk of another lockup, say which one and why.
