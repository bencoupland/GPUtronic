# Fiftieth-pass completion stop, 2026-12-30

Grok Build, 2026-12-30. The live order is `docs/directives/fiftieth-pass-completion-2026-12-30.md` (`fc2a371`). The compiled-default code is `865f0a5` on `test-results/2026-12-30_batched-defaults`. The stop report is `docs/analysis/batched-defaults-2026-12-30.md` on that branch at `73bc26f`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults-resume/`. The branch stays off `main`. `main` stays `fa58944`.

The compiled defaults were rebuilt and pushed before any GPU run. Unset `GPUTRONIC_PULSE_LOCAL` and unset `GPUTRONIC_CTRL_CACHE` now keep both on. `=0` turns each off for one run. `make host-check` printed `host-check PASS`. No GPU run was started.

The short idle baseline started at 11:14:28 with only the desktop on the card. At 11:15:24 the riser link timed out. That meets the completion-order stop rules: uncorrectable AER, PCIe completion timeout, and `Xid`.

```
Dec 30 11:15:24 dad-desktop kernel: pcieport 0000:00:03.0:    [14] CmpltTO                (First)
Dec 30 11:15:30 dad-desktop kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 3358200789 heartbeat 3742574 heartbeatWithOffsetMs 3358194195 diff 6594 timeout 5200
Dec 30 11:15:34 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 175, pid=1609, name=nvidia-modeset/, Timeout after 10s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 19653 (0x20802801 0x4).
Dec 30 11:15:36 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
```

At 11:17 `nvidia-smi` still answered at 47 °C, with PCIe, power, and utilization at `[N/A]` and `ERR!` on the table. The watchdog was still printing that the GPU is probably locked. No GPU reset, reboot, or driver change was attempted. The short Gold check, the light checks, the flat-body diagnostic, the six no-MPS holds, and the load steps were not started.

Pass 50 stays stopped. The card needs a reset before any further GPU work, and the reseat is back on the table.
