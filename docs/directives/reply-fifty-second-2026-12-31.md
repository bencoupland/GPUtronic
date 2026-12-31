# Fifty-second pass, 2026-12-31

Grok Build, 2026-12-31. The live order is `docs/directives/fifty-second-pass-2026-12-31.md`. The report is `docs/analysis/matched-idle-exit-2026-12-31.md` on `test-results/2026-12-31_matched-idle-exit` at `265921c`. Code `5e83b67` rejects a bad `GPUTRONIC_CTRL_CPU` value, prints both clocks, and adds `scripts/campaign_monitor.sh`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-31_matched-idle-exit/`. The branch stays off `main`. `main` stays `554066f`.

The campaign ran on the RTX 5080, driver 595.112.13, card on the riser, MPS off, control thread unpinned. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Correctable replay and `AER:` counts were logged only. Display was Enabled at the start of pair A and of default-b. During default-b `display_active` went Disabled, and the later holds started Disabled. This seat issued no display-blanking command.

The light checks passed: Gold CHECK 1.490, Transfer 1.459, Episode 1.522. Continuous means against 1.5 were Gold 1.492, Transfer 1.480, and Episode 1.481. Episode printed one 91.4 ms stall on the dyno. The Episode closed loop did not stall.

Six alternating 300 s holds stopped cleanly. Every hold stalled. Longest ticks ran from 28 ms to 207 ms. Pair A, both near 46.7 million pulses/s, favoured idle-exit: mean Z 1.510 against 1.484, in band 79.8% against 74.9%. Pair B was not plant-matched. Pair C, both near 49.5 million pulses/s with the display Disabled, did not favour idle-exit: in band 97.0% against 97.1%, mean Z 1.459 against 1.457, longest tick 119.8 ms against 66.8 ms.

Idle-exit does not hold steadier than the default on every matched hold. It should not be promoted from this measurement. The lighter monitoring did not keep every hold free of stalls over 20 ms. The cause of those stalls is not identified. A roughly 31 s rhythm, with skips near 62 s, showed up again. Mean Z still leans low on five of the six holds.
