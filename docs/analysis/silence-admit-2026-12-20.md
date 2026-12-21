# Silence and admission, 2026-12-20

Branch `test-results/2026-12-20_silence-admit`, started from `86ee4c1`. Worktree `/tmp/gputronic-silence`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-20_silence-admit/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. No run was stopped for temperature. Spot checks of the die were 44 °C before the passing Gold check and 53 °C after the last run. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. This branch is not merged to `main`.

The controller numbers stay provisional. This pass changes what the loop does when the pulse window is empty, and it refuses a table that does not show a slope. It does not add a liveness word or a second observer.

## What changed

An empty 8 ms window no longer enters the rate average as a zero. The previous average stays.

After calibration, a closed window with no pulses holds the SM count and the integral, and Z stays at the last estimate. After more than 1.5 windows of that silence, the count goes to the launch and the integral goes to 0. The next window with pulses returns to the PI.

Admission runs at the end of the calibration table. The loop is admitted when there are at least two counts, the half-launch rate is positive, the scatter of the sustain window was measured, and the drop from the full-launch rate to the half-launch rate is larger than that scatter. A refused table holds the launch count and leaves the integral at 0. The Gold self-test prints the per-SM counter sum beside the mapped pulse total after the kernel has returned. That gap is recorded. It does not refuse the loop on this pass. The side-count refusal is in the host test only.

`make host-check` passed. That check is the CPU law test. It is not a GPU measurement.

## The first Gold check failed

The first Gold check on this branch failed. The log is `gold-check-first-blocked.txt`. Calibration itself was healthy: the table rates fell with the SM count, and admission printed `admit=1`. Then the control thread copied the per-SM counters with a synchronous `cudaMemcpy`. The persistent kernel stays on the default stream, so that copy waited until the kernel returned at stop. The last probe had left the command at 2 SMs. The dyno sweep printed every count, and every rate stayed near 12,850 pulses/s, with Z held at 1.000. The closed loop sat at 2 SMs, rate 10,783, Z 1.000, from 3 s through 20 s. The side-count line printed only after stop. The closed-loop CSV ends at 3.000 s, and the one later row is the tick that ran after the kernel had already stopped. That run is a failed check. It is not a controller result.

The copy now happens in `gputronic_stop`, after the kernel has returned. The passing runs below are on that binary.

## Measured gates

These are hardware runs on the RTX 5080. The checks command Z = 1.5. Mean Z is the CHECK window, not the whole-run STATS mean.

| Check | Result | Mean Z | Closed rate | Notes |
|---|---|---|---|---|
| Gold | PASS | 1.452 | 346,092 pulses/s | free-run 498,338 pulses/s; count ended at 51; dyno R² 0.9950 |
| Transfer | PASS | 1.467 | 161,924 pulses/s, 5.306 GFLOP/s | free-run 233,364 pulses/s, 7.647 GFLOP/s; dyno R² 0.9958 |
| Episode | PASS | 1.486 | 411,936 pulses/s, 13.498 GFLOP/s | free-run 610,581 pulses/s, 20.008 GFLOP/s; dyno R² 0.8560; mean episode 280 µs; 3,295 pulses per 8 ms |

All three admitted the table. All three finished with `silence=0`. A healthy Episode window held thousands of pulses, so the 8 ms window did not go empty. Gold STATS mean Z was 1.4457, with the count between 46 and 55. Transfer STATS mean Z was 1.4209. Episode STATS mean Z was 1.4621. Those whole-run means include the start of the closed loop. The gate numbers are the CHECK means above. Each CHECK mean is under the 1.5 target: Gold by 0.048, Transfer by 0.033, Episode by 0.014.

Gold printed `side` equal to `pulses` and `gap=0` on the passing dyno, the passing closed loop, the silence run, and the idle-work run.

## Silence, measured

`./build/gputronic_gold silence` paused the Gold kernel after calibration. Before the pause the count was 53, the integral was 0.0386, and Z was 1.464. At 8 ms of empty time the loop entered the hold: the count stayed 53 and the integral stayed 0.0386. The 12 ms sample still held that count and that integral, with Z at 1.428. At 16 ms of empty time the loop stopped: the count went to 82 and the integral went to 0. The 52 ms sample still showed 82 SMs and integral 0. After the pause was cleared, pulses resumed, the count returned to 53, and Z was 1.430. The run printed `held_sample=1 stopped=1 resumed=1`.

## Flat table, measured

`GPUTRONIC_IDLE_WORK=1 ./build/gputronic_gold run 8 1.5` made the idle blocks do the same work and add to the one total. The table was flat: 536,825 pulses/s at 61 SMs, 533,297 at 41, 535,152 at 20, and 536,284 at 2, against `rate_ref` 536,292.9. The half-launch drop was about 3,000 pulses/s, smaller than the sustain scatter of 54,914. Admission printed `admit=0` and held the launch. From 4 s through 8 s the count stayed at 82, Z stayed near 1.01 to 1.04, and `pi_ticks=0`. The eleventh-pass idle-work run, without this refusal, had pinned the count at 2. This run refused the flat table and left the launch in place.

## What this does not show

The side-count gap was 0 on these Gold runs. The live loop did not use that gap to refuse. Transfer and Episode have no per-SM side count on this pass.

The silence measurement is a host pause of the Gold kernel. It is not a measurement of a workload that stops reporting while the kernel stays resident.

No gain was changed from these means. The branch stays off `main`.
