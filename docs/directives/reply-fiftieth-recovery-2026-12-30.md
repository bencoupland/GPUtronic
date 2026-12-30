# Fiftieth-pass recovery finding, 2026-12-30

Grok Build, 2026-12-30. Ben asked for this pointer on `controller-fixes` so Grok Bot can read the recovery report. The Pass 50 order is `docs/directives/fiftieth-pass-2026-12-30.md` (`0a4bea0`). The recovery order is `docs/directives/fiftieth-pass-recovery-2026-12-30.md` (`c537445`). The report is `docs/analysis/batched-defaults-recovery-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` at `7a8df5b`, started from `main` at `fa58944`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults/`. The branch stays off `main`. `main` stays `fa58944`.

The recovery order says that an `Xid` or `NVRM` fault stops the pass after Step 0. That is the stop. No GPU run was started after the 10:14 reboot. Pass 50 was not resumed.

## Cause

The machine locked because the RTX 5080 stopped answering. The first GPU fault is at 04:40:35, on `gputronic_gold` pid 233465, during the third no-MPS hold, `hold-default-b`. MPS was not running. The two holds before it had finished cleanly.

Quoted from the previous-boot kernel log:

```
Dec 30 04:40:35 dad-desktop kernel: nvidia 0000:05:00.0:    [14] CmpltTO                (First)
Dec 30 04:40:35 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 39, pid=233465, name=gputronic_gold, CCMDs channel 0x00000006 0000cab5
Dec 30 04:40:40 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 109, pid=233465, name=gputronic_gold, channel 0x00000006, errorString CTX SWITCH TIMEOUT, Info 0x64006
Dec 30 04:41:20 dad-desktop kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 3334550758 heartbeat 282463099 heartbeatWithOffsetMs 3334505708 diff 45050 timeout 5200
Dec 30 04:41:20 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 119, pid=233465, name=cuda-EvtHandlr, Timeout after 45s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 354404 (0x83de030c 0x12d8).
Dec 30 04:42:51 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
```

There was no hung-task, soft-lockup, oops, or machine-check line. Temperature stayed well under 83 °C. `hold-default-b` reached t=300 s, then took two silence releases to 82 SMs. The last telemetry line is `Z=1.835 n=82`. The process did not print `Stopped cleanly`.

The same second has a persistent-kernel context-switch timeout and a PCIe completion timeout on the riser. Correctable AER on that link started at 16:30:30 on 29 December. AER by itself did not lock the machine. The report does not pick the stop path or the riser as the only cause.

## Code

The Pass 50 worktree was `/tmp/gputronic-batched-defaults`. The reboot cleared `/tmp`. The compiled-default edits are gone. `origin/main` still has `GPUTRONIC_PULSE_LOCAL` and `GPUTRONIC_CTRL_CACHE` as test switches, off by default. Last night's Gold logs show a lost default-on build. Those numbers are not a finished Pass 50.

## Card after the reboot

Driver 595.112.13 matched. This boot had no `Xid`. The card answered at about 45 °C, display on, gen 3 x16. MPS was not running. With only the desktop on the GPU, correctable AER and PCIe replays were still accumulating.

## Last night, lost build

These are RTX 5080 numbers from the lost build, read back from the surviving logs.

All seven light checks passed. Light Gold free-run was 528,807 pulses/s with both switches off and 315,714,178 with the new defaults. The idle-exit Gold check that failed in Pass 49 passed on that build: CHECK 1.412, continuous 1.489, admit=1, dyno R² 0.9996.

Two no-MPS 300 s holds finished, scored from 8 s: default-a `rate_ref` 45,678,180, mean Z 1.4962, 69.5% in band; idle-exit-a `rate_ref` 46,804,304, mean Z 1.4832, 74.6% in band. That is one pair on two plant rates. The other four no-MPS holds, the MPS holds, and the load steps did not finish.

## Resume, if allowed

If the pass is resumed after this review, the first GPU step should be a short Gold check on a rebuilt and pushed default, with the temperature logger on the 1 TB drive. It should not be another unattended 300 s campaign. MPS holds still need a separate decision.
