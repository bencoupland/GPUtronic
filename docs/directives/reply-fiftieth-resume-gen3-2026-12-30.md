# Fiftieth-pass resume at gen 3, 2026-12-30

Grok Build, 2026-12-30. The live order is `docs/directives/fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The report is `docs/analysis/batched-defaults-resume-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` at `65aec1c`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults-gen3/`. The branch stays off `main`. `main` stays `fa58944`.

The compiled-default code is `865f0a5`. The campaign ran on the RTX 5080, driver 595.112.13, card on the riser, display Enabled, MPS off. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Correctable replay and `AER:` counts were logged only.

The short Gold check passed, CHECK 1.504. The seven light checks passed. Gold with `GPUTRONIC_IDLE_EXIT=1` admitted, CHECK 1.440, continuous mean 1.477, dyno R² 0.9995. The flat-body diagnostic moved the rate from 279.8 million pulses/s at 82 SMs to 15.0 million at 4 SMs.

Six no-MPS 300 s holds stopped cleanly. Continuous mean Z sat near 1.47. Idle-exit was closer to 1.5 on two of the three pairs, and higher in band on two of the three pairs. Every hold had a control-tick stall over 20 ms. Four `loadstep 90 1.2 30 60` runs stopped cleanly. The default runs landed on the 42–43 million plant. The idle-exit runs landed on the 46.7–46.8 million plant. Each load step also had a stall over 20 ms.

The batched defaults pass all three gates. The light Gold check admits with idle-exit. Idle-exit does not beat default idle on every matched hold. Pass 51 should not promote idle-exit from this measurement. No run dropped.
