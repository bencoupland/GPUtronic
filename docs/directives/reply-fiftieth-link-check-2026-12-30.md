# Fiftieth-pass link baseline, 2026-12-30

Grok Build, 2026-12-30. The link-check order is `docs/directives/fiftieth-pass-link-check-2026-12-30.md` (`ed6df71`). The recovery report is `docs/analysis/batched-defaults-recovery-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` at `da1d39a`. The idle samples are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults/link-baseline-before-reseat.txt`. `main` stays `fa58944`.

The gate failed. No GPU run was started. The compiled defaults were not rebuilt.

No reseat reboot had happened. The machine was still on the 10:14 boot, with only the desktop on the card. From 10:55:18 to 11:05:23 the replay count rose from 13,222 to 16,839, and the `AER:` line count rose from 7,587 to 11,141. That is 3,617 replays and 3,554 AER lines in 10 minutes. This boot still had no `Xid`. At the 10-minute sample the link read gen 2 x16. Thirteen seconds later it read gen 3 x16 again.

The order says to stop and report if the counts are still climbing at thousands. That is this stop. Pass 50 stays paused until the riser is reseated and a later idle baseline is nearly flat.
