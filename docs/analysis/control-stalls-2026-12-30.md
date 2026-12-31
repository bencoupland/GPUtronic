# Control-tick stalls, 2026-12-30

Fifty-first pass. Branch `test-results/2026-12-30_control-stalls`, started from `main` at `52ecc78`. Code `c145e4f` prints a wall-clock `[STALL]` line when a calibrated control-tick gap exceeds 20 ms, and pins the control thread when `GPUTRONIC_CTRL_CPU=<n>` is set. Unset leaves the thread unpinned. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_control-stalls/`.

This note is the record after Hold D. The light checks are still to run.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. Display stayed Enabled. MPS stayed off. The machine has 88 CPUs. GPU `nvidia` IRQs sit on CPUs 5, 7, 9, 46, 48, 56, and 58. The riser root-port AER IRQ sits on CPUs 18 and 62. `SCHED_FIFO` was skipped: `ulimit -r` is 0, and `sched_setscheduler` returns `EPERM`. Raising priority would need a system change.

`make host-check` printed `host-check PASS`. A short compiled-default Gold check with the light temperature guard passed: CHECK 1.506, continuous 1.500, dyno R² 1.0, free-run 276,275,792 pulses/s, max tick 1,761 µs, no `[STALL]` line. Mean Z against 1.5 was 1.500 on the continuous window.

## Hold A, Pass 50 monitoring

Hold A ran `./build/gputronic_gold run 300 1.5` on the full-pipe plant, compiled defaults, default idle, unpinned. Monitoring matched Pass 50: every 1 s the guard read temperature twice, then `fault-check.sh --live` scanned the last 20 s of the kernel journal, dumped full `nvidia-smi`, and read temperature again.

The hold stopped cleanly. `rate_ref` was 40,871,704 pulses/s. From 8 s to 300 s, mean Z was 1.4908, 75.1% in band, count 53.59 (44–58). Mean Z against 1.5 was 1.4908. `plant=0`. Silence releases 0. `integral_on_rail=0`.

Gold printed six `[STALL]` lines. CSV gaps matched them:

| csv t | gap | wall start |
|---|---|---|
| 34.704 s | 35.9 ms | 22:45:34.327 |
| 35.101 s | 46.0 ms | 22:45:34.724 |
| 97.816 s | 64.1 ms | 22:46:37.438 |
| 160.222 s | 114.3 ms | 22:47:39.844 |
| 284.860 s | 25.5 ms | 22:49:44.483 |
| 285.265 s | 230.8 ms | 22:49:44.888 |

The longest tick was 230,839 µs. Pass 50 monitoring reproduced the stalls.

Spacing between stall starts was 0.397 s, 62.714 s, 62.406 s, 124.639 s, and 0.405 s. That is the same timed pattern Pass 50 reported.

Within 50 ms of each stall start:

- Stall 1 started 8.9 ms after a full `nvidia-smi` call began. That call lasted 39.7 ms and covered the 35.9 ms stall. No kernel `AER:` line fell in the stall window. The journal was in an `aer_ratelimit` hole; the next `AER:` burst resumed 171 ms after the stall start.
- Stalls 2, 3, and 6 had no `nvidia-smi` or fault-watch call inside the stall, and no `AER:` line in the ±50 ms window.
- Stall 4 had seven `AER:` lines in the window, the first 9.1 ms before the stall start.
- Stall 5 had two `AER:` lines in the window.

Chance coverage of a ±50 ms window was 18.3% for `AER:` lines, 21.2% for `nvidia-smi` starts, and 8.7% for fault-watch starts. Two of six stalls had an `AER:` line within 50 ms of the printed resume time. Zero of six had a fault-watch start within 50 ms of the resume time. The live fault watch itself took a median 118 ms, with a full `nvidia-smi` median of 39 ms.

Hold A therefore shows that Pass 50's stalls are back on this boot, that they still look timed, and that most of them do not start inside a fault-watch poll. One stall did overlap a full `nvidia-smi` dump. Hold B turns that watch off.

## Hold B, watch off

Hold B used the same plant, compiled defaults, default idle, and unpinned control thread. The in-run fault watch was off. The 1 Hz temperature guard stayed. Link speed was sampled every 10 s. Before-and-after fault checks stayed.

The hold stopped cleanly. `rate_ref` was 41,291,704 pulses/s. From 8 s to 300 s, mean Z was 1.4814, 76.6% in band, count 48.96 (47–56). Mean Z against 1.5 was 1.4814. `plant=0`. Silence releases 0. `integral_on_rail=0`.

Gold printed no `[STALL]` line. The CSV had no gap over 20 ms. Longest tick was 1,850 µs. Longest pulse gap was 4,284 µs. Every 10 s link sample read gen 3 x16.

The kernel still logged 1,936 `AER:` lines during the hold, 385.8 lines/min, against Hold A's 406.2 lines/min. Replay rollover count rose from 25 to 29. Correctable link noise continued. The 22–147 ms stalls did not.

Turning off the Pass 50 in-run watch brought this hold back under 20 ms. The remaining 1 Hz temperature poll did not recreate the stalls. Hold C repeats Hold B with the control thread pinned to CPU 10.

## Hold C, control thread pinned

Hold C repeated Hold B with `GPUTRONIC_CTRL_CPU=10`. CPU 10 is on NUMA node 0 and is not in the GPU or AER IRQ affinity lists. Gold printed `[CTRL] cpu=10`. The matching thread's allowed CPU list was `10`. Other Gold threads stayed on `0-87`.

The hold stopped cleanly. `rate_ref` was 41,705,044 pulses/s. From 8 s to 300 s, mean Z was 1.4592, 73.7% in band, count 49.20 (48–54). Mean Z against 1.5 was 1.4592. `plant=0`. Silence releases 0.

Gold printed no `[STALL]` line. The CSV had no gap over 20 ms. Longest tick was 7,368 µs. Longest pulse gap was 7,436 µs. Every 10 s link sample read gen 3 x16. The hold started at 23:00:02, one second after the hourly `timeshift --check` cron, and still had no stall over 20 ms.

The kernel logged 1,897 `AER:` lines, 378.6 lines/min. Pinning kept the hold under 20 ms. It did not beat Hold B: Hold B's longest tick was 1,850 µs, and Hold C's was 7,368 µs. Hold D therefore repeats Hold B, not Hold C, with `GPUTRONIC_IDLE_EXIT=1`.

## Hold D, idle-exit on the Hold B setup

Hold D repeated Hold B with `GPUTRONIC_IDLE_EXIT=1`. The control thread stayed unpinned. Gold printed `[IDLE] exit on` and created 128 spawn streams before the persistent kernel.

The hold stopped cleanly. `rate_ref` was 49,418,188 pulses/s. From 8 s to 300 s, mean Z was 1.4656, 95.9% in band, count 55.61 (54–60). Mean Z against 1.5 was 1.4656. `plant=0`. Silence releases 0. Spawns 665, median 31 µs, max 262 µs. No `[SPAWN] stuck`. Live count 56.

Gold printed no `[STALL]` line. The CSV had no gap over 20 ms. Longest tick was 1,910 µs. The kernel logged 1,823 `AER:` lines, 363.3 lines/min.

Before Hold D the idle link read gen 1, and `display_active` read Disabled. This seat issued no display-blanking command. The first 10 s sample of the hold still read gen 1; the other 30 samples read gen 3 x16. After the hold the link again read gen 1 at idle. Correctable link counts stayed logged only.
