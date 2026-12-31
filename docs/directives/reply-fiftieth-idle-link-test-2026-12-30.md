# Fiftieth-pass idle link test, gen 3 fail, 2026-12-30

Grok Build, 2026-12-30. The live order is `docs/directives/fiftieth-pass-idle-link-test-2026-12-30.md` (`86a1c2b`). The report is `docs/analysis/idle-link-test-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` at `bf1a44f`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_idle-link-test/`. The branch stays off `main`. `main` stays `fa58944`.

After the 17:01 reboot the card answered: driver 595.112.13, gen 3 x16, no GPU `Xid`, no `CmpltTO`, no uncorrectable AER. The 30-minute idle test then ran with only the desktop on the card. No GPUtronic run was started.

The card did not drop. From 17:06:46 to 17:36:58, replays since reset rose from 748 to 5,321, and `AER:` lines rose from 1,173 to 7,844. That is 4,573 replays and 6,671 AER lines in 30 minutes. The sampled link speed read gen 3, then gen 2, then gen 1. Temperature stayed readable, 39 °C to 44 °C.

The gen 3 idle test failed. The counts climbed by thousands. The next step in the order is a gen 2 retest after Ben sets that slot in the BIOS. Pass 50 stays paused.
