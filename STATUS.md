# GPUtronic Status – Gold 1.0.0

## Current Working State

**GPUtronic Gold 1.0.0**, changed 2026-09-23. Full speed is every SM running. The aim is to get close to the rate you asked for when the workload is not ideal. The sleep-duration version is in `archive/gold-1.0.0-nanosleep/`.

| Item | Value |
|------|--------|
| Binary | `build/gputronic_gold` |
| Header | `include/gputronic.h` |
| Source | `src/gputronic_gold.cu` |
| Transfer | `src/gputronic_transfer.cu` |
| Episode | `src/gputronic_episode.cu` |
| Show | `make show` → `results/gputronic_show.html` |
| Sweep | `./build/gputronic_show sweep` → `results/gputronic_sweep.svg` |
| Library | `make lib` → `build/libgputronic_gold.a` |
| Nanosleep archive | `archive/gold-1.0.0-nanosleep/` |
| Control period | 10 µs path; rate formed over about 1–8 ms (8 ms is the steady end) |
| Z model | Sustained-window `Z = rate_ref / rate` (free-run ≈ 1.0) |
| Target Z | 1.5 |
| Gains | Kp=1.0, Ki=1.5, Kd=0. The four-point table sets `n_ff` and `sms_per_u`. |
| Policy | Two-sided PI around `n_ff` + 2-state Kalman. Deadband 0.08 holds the count and freezes the integral. Clamp is 20% of the launch, 16.40 SMs of 82 on this card. The SM command moves at most 1 SM per 4 ms. When error and integral have opposite signs, the integral increment is scaled by 3. Smooth deadband stays off unless a run sets it. `GPUTRONIC_SLEW_SMS=0` or `GPUTRONIC_SLEW_MS=0` turns the slew limiter off. `GPUTRONIC_I_UNWIND=0` or `1` turns the unwind off. Any other set value prints a `[WARN]` line and stays on 3. GPU campaigns use `scripts/gpu_guard.sh`, which stops a run at 83 °C or when the temperature cannot be read. |
| Actuator | `active_sms`. Idle SMs skip the work and do not pulse. Floor 2. Launch leaves 2 SMs with no block. |
| Tachometer | `atomicAdd` on aggregate `total_work_pulses`. Optional per-SM tally, off unless `GPUTRONIC_SM_ACCUM` is set. |
| Tensor sensor | Off unless `GPUTRONIC_TENSOR_SENSOR=1`. On this 5080 it cut the CUDA rate about 39% and its Z matched the CUDA Z. |

## Verified on RTX 5080 (2026-09-23, after the width remake)

```
make gold && ./build/gputronic_gold check
→ GOLD GATE: dyno=PASS closedloop=PASS

make transfer && ./build/gputronic_transfer check
→ TRANSFER GATE: dyno=PASS closedloop=PASS

make episode && ./build/gputronic_episode check
→ EPISODE GATE: dyno=PASS closedloop=PASS
```

- Zero-copy: host_ctrl == device_ctrl (mapped)
- Free-run Z ≈ 1.0 after the sustained calibration
- 2026-10-12, this law, tensor sensor off, deadband 0.08, same 5080: Gold free-run 541k pulses/s, closed 363k, gate mean Z 1.463. Transfer 8.48 to 6.03 GFLOP/s, mean Z 1.450. Episode 22.38 to 14.94 GFLOP/s, mean Z 1.468. All three gates passed. Those October checks used Kp 0.55 and Ki 0.08.
- 2026-12-26, landed binary, test switches off, same 5080, hardware: Gold CHECK 1.482, `z_cont` 1.473. Transfer CHECK 1.480, `z_cont` 1.474. Episode CHECK 1.462, `z_cont` 1.495. All three gates passed. The run printed Ki 0.3500 and a maximum integral correction of 16.40 SMs of 82.
- 2026-12-26, `main` (`25ba249`), gain and slew env vars unset, same 5080: startup printed Kp 1.000, Ki 1.5000, Kd 0.0000, slew 1 SM / 4 ms, and the 8 ms window. Gold CHECK 1.519, `z_cont` 1.473, 71.4% of continuous ticks in the 0.08 band. Transfer CHECK 1.438, `z_cont` 1.474, 70.9% in band. Episode CHECK 1.438, `z_cont` 1.478, 69.2% in band. All three gates passed. Two full-pipe load steps kept every scored plateau step at ±1 SM. Trailing 1 s stay was 1.000–2.805 s up and 2.391–2.644 s down. The 90 s hold sat at continuous Z 1.478, 67.4% in band. Landed on `main` at `25ba249`. Detail is `docs/analysis/promote-slew-defaults-2026-12-26.md` on `test-results/2026-12-26_promote-slew-defaults` at `2b866b0`.
- 2026-12-29, results branch, compiled unwind k = 3, gain, slew, and unwind env vars unset, same 5080, hardware, driver 595.112.07: Gold CHECK 1.455, `z_cont` 1.463, 76.4% in band. Transfer CHECK 1.468, `z_cont` 1.462, 77.1% in band. Episode CHECK 1.521, `z_cont` 1.459, 66.4% in band. All three gates passed. A back-to-back Gold check with `GPUTRONIC_I_UNWIND=0` passed at CHECK 1.518 and `z_cont` 1.472. The Transfer check, the Episode check, and that unwind-off Gold check ran after `nvidia-smi` lost the temperature reading. Two full-pipe load steps kept the 1 s down stay at 1.054 s and 1.000 s. The same-session unwind-off load step stayed at 2.670 s.
- 2026-12-29, same results branch, matched driver 595.112.13 after reboot, hardware: Gold CHECK 1.476, `z_cont` 1.481, 80.8% in band. Transfer CHECK 1.491, `z_cont` 1.481, 78.4% in band. Episode CHECK 1.448, `z_cont` 1.485, 69.7% in band. All three gates passed. A back-to-back Gold check with `GPUTRONIC_I_UNWIND=0` passed at CHECK 1.490 and `z_cont` 1.496. The load steps and the 90 s hold were not rerun. Landed on `main` at `01e731c`. Detail is `docs/analysis/promote-unwind-2026-12-29.md` on `test-results/2026-12-29_promote-unwind` at `3c3fb45`. The compiled-law measurement is `763cb1b`.
- 2026-12-29, results branch, new-driver proof, gain, slew, and unwind env vars unset, same 5080, hardware, driver 595.112.13: Gold CHECK 1.451, `z_cont` 1.465, 87.7% in band. Transfer CHECK 1.440, `z_cont` 1.465, 87.4% in band. Episode CHECK 1.448, `z_cont` 1.470, 83.3% in band. All three gates passed. Two compiled load steps were clean and landed on two plants, `rate_ref` 42,463,132 and 46,810,320. The 46.8 million compiled step kept the 1 s down stay at 1.217 s. The same-session unwind-off step stayed at 3.121 s. The 90 s hold sat at continuous Z 1.4795, 77.0% in band. Detail is `docs/analysis/new-driver-proof-2026-12-29.md` on `test-results/2026-12-29_new-driver-proof` at `0497465`. Landed on `main` at `819213b`.
- 2026-12-29, results branch, competing GPU load, compiled defaults, driver 595.112.13: a turned-off SM stays occupied in the default and `IDLE_QUIET` idle modes. Without MPS, two processes time-slice the card and the neighbour kept 61–68% of its alone rate at every held count. Under MPS, `IDLE_EXIT` and `RELAUNCH` freed the leftover SMs (neighbour on 43 SMs at hold 41, 64 at hold 20). `IDLE_EXIT` short holds without a neighbour ran 97.6–98.9% in band, but all three MPS closed-loop `IDLE_EXIT` runs froze the control thread for 32–84 s inside one spawn (spawn 57). Neighbour arrival triggered plant recalibration; the default MPS run stayed at Z 1.17 with the integral on the rail after the neighbour left. Checks: Gold `z_cont` 1.485, Transfer 1.489, Episode 1.488, all PASS. Landed on `main` at `1e08d9b`. Detail is `docs/analysis/competing-load-2026-12-29.md` on `test-results/2026-12-29_competing-load` at `3544448`.
- 2026-12-30, results branch, idle-exit freeze, compiled defaults, driver 595.112.13: the freeze was the control thread blocking in `cuStreamCreate` on the 57th idle-exit spawn. With streams pre-created and refills on a spawner thread, nine 300 s full-pipe `IDLE_EXIT` holds (2 without MPS, 5 with, 2 with 32 connections) finished clean, longest control tick under 9 ms, 63.7–85.1% in band. The Pass 48 stuck reference did not reproduce and `reason=return` never fired. Checks on compiled defaults: Gold `z_cont` 1.469, Transfer 1.493, Episode 1.475, all PASS. The light Gold check fails with `IDLE_EXIT` (flat dyno, also on old `main`). Landed on `main` at `ec99d2a`. Detail is `docs/analysis/idle-exit-freeze-2026-12-30.md` on `test-results/2026-12-30_idle-exit-freeze` at `1c87dcb`.
- 2026-12-30, results branch, batched defaults, gen 3 on the weak riser (correctable link counts logged only, no drop), driver 595.112.13: with `PULSE_LOCAL` and `CTRL_CACHE` compiled on, Gold CHECK 1.444 (`z_cont` 1.494), Transfer 1.498 (1.482), Episode 1.474 (1.492), all PASS; the switches-off and idle-exit Gold checks also passed. Light Gold free-run rose to about 282 M pulses/s (Pass 49 flat near 510 k), and live SM count now moves it (280 M at 82 SMs to 15 M at 4). Six matched no-MPS 300 s holds: default idle 67.5% in band on average, idle-exit 73.5%, idle-exit ahead on two of three pairs; every hold and load step had control-tick stalls of 22–147 ms (Pass 49 under 9 ms). Landed on `main` at `17fd308`. Detail is `docs/analysis/batched-defaults-resume-2026-12-30.md` on `test-results/2026-12-30_batched-defaults` at `65aec1c`.
- 2026-12-30, results branch, control-tick stalls, compiled defaults, driver 595.112.13, card on the riser, MPS off: Hold A, with the Pass 50 monitoring, printed six stalls from 25.5 ms to 230.8 ms, mean Z 1.4908, 75.1% in band. Hold B turned the 1 Hz in-run fault watch off and kept the 1 Hz temperature guard: no stall, longest tick 1,850 µs, mean Z 1.4814, 76.6% in band. Hold C pinned the control thread to CPU 10: longest tick 7,368 µs, mean Z 1.4592, 73.7% in band, behind Hold B. Hold D repeated Hold B with `GPUTRONIC_IDLE_EXIT=1`: longest tick 1,910 µs, mean Z 1.4656, 95.9% in band. Light checks with the Hold B monitoring: Gold CHECK 1.466, Transfer 1.479, Episode 1.459, 91.2–93.1% in band, all PASS, no stall. The stalls came from the Pass 50 1 Hz in-run fault watch (a journal scan plus a full `nvidia-smi` each second). The AER rate was similar on every hold (363–406 lines/min), so it was not the cause. `SCHED_FIFO` was skipped (`EPERM`). Landed on `main` at `58006aa`. Detail is `docs/analysis/control-stalls-2026-12-30.md` on `test-results/2026-12-30_control-stalls` at `2ea314d`.
- 2026-12-31, results branch, matched idle-exit comparison, compiled defaults, driver 595.112.13, card on the riser, MPS off: six alternating 300 s holds with the lighter monitoring. Idle-exit was not promoted: of the matched pairs, idle-exit won one (pair A, 79.8% in band against 74.9%) and the other was a tie (pair C, 97.0% against 97.1%); pair B was not plant-matched. The stalls came back on all six holds, with 28 in total at 21–207 ms on a roughly 31.25 s beat; the cause is unknown. No GPU Xid, heartbeat loss, or other stop fault. Light checks all PASS. The CPU-pin fix, the clock stamps and `scripts/campaign_monitor.sh` landed. Landed on `main` at `e6df5fb`. Detail is `docs/analysis/matched-idle-exit-2026-12-31.md` on `test-results/2026-12-31_matched-idle-exit` at `265921c`.
- 2027-01-01, results branch, beat trace, compiled defaults, driver 595.112.13, card on the riser, MPS off: Holds A to F all stalled. The stalls happened even with no monitoring. Traced stalls caught the control thread in filesystem waits while Gold's tick CSV was being written back to the 1 TB drive. The CSV-on-tmpfs hold (G) had 0 stalls and a 1.6 ms longest tick. The beat tracer `scripts/beat_trace.py` is off by default, heavy (about one CPU core), and needs repair before reuse. The light checks slid further: Gold 62.2% in band, Transfer 42.4%, Episode 59.4%, all gates PASS. No GPU Xid, heartbeat loss, or other stop fault. No kernel parameter changed. Landed on `main` at `90cc57e`. Detail is `docs/analysis/beat-trace-2027-01-01.md` on `test-results/2027-01-01_beat-trace` at `6705c34`.
- 2027-01-01, results branch, memory logs and the in-band slide, compiled defaults, driver 595.112.13, card on the riser, MPS off: campaign output goes to tmpfs through `scripts/memory_logs.sh`, then is copied to the 1 TB drive and checked by size and sha256. Memory logging held: 0 stalls, longest tick 3.0 ms, every copy verified. The slide follows conditions, not code: the Pass 51 and current builds matched on the same boot. Display-on runs were 47–68% in band. Display-off runs were 85–96% on the 49 M plant, with Z around 1.466. This is not yet proven, because the display only changed once. The memory-log wrapper fix `7f05001` refuses an existing archive destination, restores results/ after an interruption, and waits for the wrapper log before copying. No GPU Xid, heartbeat loss, or other stop fault. The law was not changed. Landed on `main` at `1960561`. Detail is `docs/analysis/memory-logs-slide-2027-01-01.md` on `test-results/2027-01-01_memory-logs-slide` at `7f05001`.
- 2027-01-01, results branch, display on/off comparison, compiled defaults, driver 595.112.13, card on the riser, MPS off: six 300 s holds and twelve light checks. With the display on, the plant is about 47 M and 78–81% in band. With it off, about 49 M and 97%. Forcing the display off matched natural sleep. With the display on there is a 7.5 Hz wave; its link to the desktop is inferred. Low Z comes from the calibration interpolating Z linearly, which starts about 1.4 SMs high and parks inside the deadband. Median Z was 1.455 in both display states. Zero stalls. No GPU Xid, heartbeat loss, or other stop fault. The display was restored to on. The control law was not changed. Landed on `main` at `c302509`. Detail is `docs/analysis/display-ab-2027-01-01.md` on `test-results/2027-01-01_display-ab` at `e8fef0d`.
- Open loop at 46 SMs: Z standard deviation 0.051, every bin at 46. The per-SM tally summed to the pulse counter (100 ms ratio 1.000, correlation 0.995). Working SMs varied (29% coefficient of variation).
- The 2026-09-23 one-sided law, for comparison, held mean Z about 1.36–1.38. Calibration is about 3 s: 1.8 s reference plus four 300 ms table steps.
- The count that holds 1.5 is not one number. It comes from the table on the kernel that is running.

## How to run

```bash
make gold
./build/gputronic_gold check
./build/gputronic_gold dyno
./build/gputronic_gold run 30
make transfer && ./build/gputronic_transfer check
make demo
```

## What 1.0 learned from the transfer plant

1. Peak-EMA `rate_ref` inflates Z and can swallow target 1.5
2. 10 µs rate EMA cannot observe a ~300 µs plant
3. (History, sleep control) The old default `sleep_scale=1.2e5` commanded ~8 µs — inside the nanosleep dead zone
4. Mapped atomics dominate the loop; batch work between pulses
5. With sleep as the control, the limit had to reach about 500 µs or the command did nothing

## Proof demo (episode, Gold frozen)

`./build/gputronic_episode proof` — 2026-09-21, this 5080, stock 10 µs path.

32768 tiles/pulse. Without the counter (reference kernel): 1367 GFLOP/s. With the counter on, Z_hat 1.02: 1247 GFLOP/s, so counting costs about 9%. Host wait of half the launch holds Z 1.50 with FLOPs on the same slope. Stock PI then releases to 1240 GFLOP/s. Closed-loop wall Z is 1.34, banging on the clamp, same character as Gold. Detail in `EPISODE.md`.

## Next

1. One shared counter that keeps going after a kernel returns, in code we compile ourselves. Not started.
2. Only then a hardware counter through the stock driver, on a program we do not modify.
3. A GTX 1080 run. Pascal (`sm_61`) does not build yet. It has not been executed there.
4. Keep the three checks passing. Do not retune Kp or Ki. Do not clone llama.cpp in place of 1.

## Legacy note

Pre-Gold Cyberpunk v1.13 equilibrium remains historical high-water for *game* coupling. Pre-Gold tree: `archive/pre-gold-2026-05/`.

---
*Last updated: 2027-01-02 — `main` (`c302509`) compiled defaults Kp 1.0, Ki 1.5, slew 1 SM / 4 ms, opposing-sign integral unwind k = 3; fail-closed GPU guard; three gates pass on driver 595.112.13 with env vars unset; neighbour tool; idle-exit freeze fixed behind its test switch; Gold pulse batch and 1 ms control cache compiled on; wall-clock stall line and control-thread pin test switch; CPU-pin fix, clock stamps and `scripts/campaign_monitor.sh`; idle-exit not promoted; beat tracer off by default and needs repair before reuse; light checks slid further; memory logging with verified archiving; in-band slide follows conditions, not code; display off gives about 49 M and 97% in band, display on about 47 M and 78–81%*
