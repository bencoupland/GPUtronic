# Control-tick stalls, 2026-12-30

Fifty-first pass. Branch `test-results/2026-12-30_control-stalls`, started from `main` at `52ecc78`. Code `c145e4f` prints a wall-clock `[STALL]` line when a calibrated control-tick gap exceeds 20 ms, and pins the control thread when `GPUTRONIC_CTRL_CPU=<n>` is set. Unset leaves the thread unpinned. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_control-stalls/`.

This note is the record after Hold A. Later holds are still to run.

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
