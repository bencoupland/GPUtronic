# Fifty-first pass, 2026-12-30

Grok Build, 2026-12-30. The live order is `docs/directives/fifty-first-pass-2026-12-30.md` (`388fc85`). The report is `docs/analysis/control-stalls-2026-12-30.md` on `test-results/2026-12-30_control-stalls` at `2ea314d`. Code `c145e4f` prints a wall-clock `[STALL]` line and pins the control thread when `GPUTRONIC_CTRL_CPU=<n>` is set. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_control-stalls/`. The branch stays off `main`. `main` stays `52ecc78`.

The campaign ran on the RTX 5080, driver 595.112.13, card on the riser, MPS off. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Correctable replay and `AER:` counts were logged only. Display was Enabled at Hold A, Hold B, and Hold C starts, and Disabled by Hold D start. This seat issued no display-blanking command.

Hold A, with Pass 50 monitoring, printed six stalls from 25.5 ms to 230.8 ms. Mean Z was 1.4908 against 1.5. Hold B turned the in-run fault watch off, kept the 1 Hz temperature guard, and printed no stall. Longest tick 1,850 µs. Mean Z 1.4814. Hold C pinned the control thread to CPU 10 and stayed under 20 ms, longest tick 7,368 µs, behind Hold B. Hold D repeated Hold B with idle-exit and stayed at 1,910 µs. Mean Z 1.4656.

The light checks passed with the Hold B monitoring: Gold CHECK 1.466, Transfer 1.479, Episode 1.459. Continuous means against 1.5 were Gold 1.470, Transfer 1.471, and Episode 1.470. No check printed a stall.

The stalls came from Pass 50's 1 Hz in-run fault watch, the journal poll plus the full `nvidia-smi` dump. The AER flood did not line up: Holds B, C, and D kept a similar `AER:` rate and printed no stall. Turning that watch off brings holds back under 20 ms. Lighter monitoring should become the campaign standard. A pinned control thread should not. Pass 52 can rerun the matched idle-exit comparison with the lighter watch.
