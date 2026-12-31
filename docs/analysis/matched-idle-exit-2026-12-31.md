# Matched idle-exit comparison, 2026-12-31

Fifty-second pass. Branch `test-results/2026-12-31_matched-idle-exit`, started from `main` at `554066f`. Code `5e83b67` rejects a bad `GPUTRONIC_CTRL_CPU` value, prints both clocks, and adds `scripts/campaign_monitor.sh`. The compiled law is unchanged. Idle-exit stayed a test switch. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-31_matched-idle-exit/`.

Every number below was measured on the RTX 5080. Nothing in this note is modelled.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. MPS stayed off. The control thread stayed unpinned. Gain, slew, and unwind env vars were unset. Holds used the full-pipe plant: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_WORK_LOAD=1`, target Z 1.5.

The machine was on the 2026-12-30 17:01 boot. At 02:13:39 the die was 38 °C, `display_active` read Enabled, and the idle link read gen 3 x16. This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss. Correctable replay and `AER:` counts were already high. Those counts are logged only.

`make host-check` printed `host-check PASS`. Gold printed `pulse_local=1`, `ctrl_cache=1`, `Kp=1.000`, `Ki=1.5000`, and `i_unwind=3.0000`.

Link rules followed the Pass 50 gen 3 resume. A stop would have been a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C. None of those fired.

## Clocks

Both clocks were kept. The control tick still measures gaps with `CLOCK_MONOTONIC`. The kernel journal is wall clock. Gold prints `[CLOCK]` at start and at stop with `CLOCK_REALTIME`, `CLOCK_MONOTONIC`, and `offset_s = realtime - monotonic`. A calibrated gap over 20 ms prints `[STALL]` with both clocks. Stall start is the printed resume time minus the printed gap.

The monitor stamps every line with the same pair. On every hold the Gold offset stayed `1798675291.077550`. The monitor offset stayed within a few microseconds of that. A stall can be placed against the monitor and the journal by adding the recorded offset to the monotonic time, or by using the printed wall time directly.

## Lighter monitoring

`scripts/campaign_monitor.sh` is the campaign monitor.

Before and after each run, once each, it checks the driver match, a readable temperature, `nvidia-smi` `ERR!`, GPU `Xid`, GSP heartbeat loss, `CmpltTO`, and uncorrectable AER. It records `display_active`, idle link speed, replay counts, and the `AER:` line count. The full journal scan and the full `nvidia-smi` dump happen only in those before-and-after checks, while the control loop is not running.

During the run it reads temperature through `scripts/gpu_guard.sh` and stops at 83 °C or on an unreadable temperature. It samples link speed, width, and `display_active` every 10 s with a query, not a full dump. It does not scan the journal during the run. After the run it writes the kernel journal for the run window, two seconds before the start stamp and two seconds after the end stamp.

The temperature loop was asked for 1 Hz. The measured interval was about 1.09 s, because each sample also stamps both clocks. That rate is light compared with Pass 50's once-a-second journal scan and full `nvidia-smi` dump. Pass 51 Hold B used a 1 Hz temperature guard and a 10 s link sample and stayed under 2 ms. `gpu_guard` stayed in force. Correctable AER and replay counts did not stop a run.

## Pin proof

`GPUTRONIC_CTRL_CPU=abc` printed `[WARN] GPUTRONIC_CTRL_CPU=abc is not a CPU index; control thread stays unpinned`. The short run stopped cleanly. No `[CTRL] cpu=` line appeared. The default stayed unpinned, and every measured run on this pass left the pin unset.

## Short Gold check

The first GPU run was one short compiled-default Gold check on the pushed build, with the lighter monitoring. It ran from 02:14:27 to 02:15:07 and stopped cleanly. CHECK mean 1.468, continuous mean 1.493, dyno R² 1.0000, free-run 268,570,578 pulses/s. Closed-loop longest tick 724 µs. No `[STALL]` line. Mean Z against 1.5 was 1.493 on the continuous window. Die temperature went from 40 °C to 46 °C.

## Light checks

The light checks used the same lighter monitoring. The control thread stayed unpinned. Each check kept its own CSV. In-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode.

| Check | CHECK mean | Continuous mean | In-band share | Dyno R² | Admission | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gold, compiled defaults | 1.490 | 1.492 | 77.8% | 0.9999 | 1 | PASS |
| Transfer, compiled defaults | 1.459 | 1.480 | 80.0% | 0.9937 | 1 | PASS |
| Episode, compiled defaults | 1.522 | 1.481 | 56.4% | 0.8609 | 1 | PASS |

Against the 1.5 request, the continuous means were Gold 1.492, Transfer 1.480, and Episode 1.481. Gold free-run was 272,929,251 pulses/s. Transfer free-run was 237,173.5 pulses/s. Episode free-run was 641,658.7 pulses/s.

Gold closed-loop longest tick was 332 µs. Transfer closed-loop longest tick was 1,306 µs. Episode closed-loop longest tick was 188 µs. Gold and Transfer printed no `[STALL]` line. Episode printed one stall on the dyno, `[STALL] wall=1798708970.029 mono=33678.951 gap_us=91446`. The Episode closed loop did not stall. All three gates passed. All three stopped cleanly.

`display_active` stayed Enabled through the light checks. The idle link stayed gen 3 x16. Link counts, logged only: Gold, before 64,497 replays and 60,919 `AER:` lines, after 1,635 replays and 61,440 `AER:` lines; Transfer, before 1,798 replays and 61,666 `AER:` lines, after 28,896 replays and 62,295 `AER:` lines; Episode, before 29,067 replays and 62,520 `AER:` lines, after 55,955 replays and 63,137 `AER:` lines. The Gold replay counter rolled.

## Holds

Six 300 s holds ran back to back, default then idle-exit, three pairs. Each hold used the lighter monitoring. Scored window is 8 s to 300 s. Every hold stopped cleanly, admitted, printed `plant=0`, and printed `integral_on_rail=0`. Silence releases were 0.

| Hold | `rate_ref` | Mean Z | In band | Count | Longest tick | Stalls | `AER:` lines | Temp |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| default-a | 46,716,532 | 1.4836 | 74.9% | 55.34 (50–60) | 207,358 µs | 5 | 1,993 | 47–64 °C |
| exit-a | 46,695,080 | 1.5101 | 79.8% | 57.86 (52–64) | 84,702 µs | 4 | 1,950 | 42–61 °C |
| default-b | 42,431,968 | 1.4647 | 86.4% | 51.33 (42–59) | 92,571 µs | 8 | 1,914 | 42–62 °C |
| exit-b | 49,650,432 | 1.4602 | 97.3% | 56.00 (48–60) | 81,037 µs | 3 | 1,795 | 40–61 °C |
| default-c | 49,654,716 | 1.4573 | 97.1% | 56.76 (49–59) | 66,792 µs | 3 | 1,798 | 40–64 °C |
| exit-c | 49,504,436 | 1.4593 | 97.0% | 55.75 (50–59) | 119,778 µs | 5 | 1,777 | 40–61 °C |

Mean Z against 1.5 is the mean Z column. `AER:` counts are from the dumped kernel journal for the run window. Rates were 395.4, 387.6, 380.2, 357.0, 357.5, and 353.3 lines/min.

Idle-exit holds printed no `[SPAWN] stuck`. exit-a spawned 2,621 times, median 29 µs, p99 63 µs, max 280 µs, live count 59. exit-b spawned 426 times, median 40 µs, p99 142 µs, max 284 µs, live count 56. exit-c spawned 438 times, median 37 µs, p99 170 µs, max 246 µs, live count 56.

### default-a

Started 02:25:08 with `display_active` Enabled and idle link gen 3 x16. All 30 in-run link samples read gen 3 x16 and Enabled. CSV gaps matched the five `[STALL]` lines:

| csv t | gap | wall start |
| --- | ---: | --- |
| 63.415 s | 91.8 ms | 02:26:12.111 |
| 94.671 s | 46.4 ms | 02:26:43.412 |
| 125.944 s | 143.0 ms | 02:27:14.587 |
| 157.164 s | 28.3 ms | 02:27:45.923 |
| 250.851 s | 207.4 ms | 02:29:19.431 |

Spacing between stall starts was 31.256 s, 31.272 s, 31.220 s, and 93.687 s. Before: 56,231 replays, rollover 30, 63,518 `AER:` lines. After: 8,860 replays, rollover 30, 65,735 `AER:` lines. The replay counter rolled.

### exit-a

Started 02:31:38 with `display_active` Enabled and idle link gen 3 x16. All 30 in-run link samples read gen 3 x16 and Enabled.

| csv t | gap | wall start |
| --- | ---: | --- |
| 63.744 s | 56.8 ms | 02:32:42.829 |
| 94.648 s | 79.5 ms | 02:33:13.710 |
| 188.736 s | 84.7 ms | 02:34:47.793 |
| 219.699 s | 21.3 ms | 02:35:18.819 |

Spacing was 30.904 s, 94.089 s, and 30.962 s. Before: 9,399 replays, rollover 30, 66,003 `AER:` lines. After: 28,401 replays, rollover 30, 68,201 `AER:` lines.

### default-b

Started 02:38:12 with `display_active` Enabled and idle link gen 3 x16. The first 16 link samples read Enabled. The sample at 02:40:44.994 still read Enabled. The sample at 02:40:55.143 read Disabled. The last 14 samples read Disabled. All 30 samples read gen 3. This seat issued no display-blanking command. After the hold the idle link read gen 1 and `display_active` read Disabled.

| csv t | gap | wall start |
| --- | ---: | --- |
| 20.166 s | 20.8 ms | 02:38:33.340 |
| 30.763 s | 48.3 ms | 02:38:43.909 |
| 93.337 s | 92.6 ms | 02:39:46.438 |
| 124.595 s | 24.4 ms | 02:40:17.764 |
| 124.652 s | 56.8 ms | 02:40:17.789 |
| 156.946 s | 73.4 ms | 02:40:50.066 |
| 188.623 s | 58.4 ms | 02:41:21.758 |
| 220.391 s | 63.2 ms | 02:41:53.521 |

A 13.5 ms gap at csv t 20.142 sat just before the first stall. Spacing of the gaps at or above 8 ms was 0.025 s, 10.597 s, 62.573 s, 31.259 s, 0.057 s, 32.294 s, 31.677 s, and 31.768 s. Before: 29,504 replays, rollover 30, 68,512 `AER:` lines. After: 49,869 replays, rollover 32, 70,594 `AER:` lines.

### exit-b

Started 02:44:47 with `display_active` Disabled and idle link gen 1 x16. The first in-run sample still read gen 1. The other 29 samples read gen 3 x16. All 30 samples read Disabled.

| csv t | gap | wall start |
| --- | ---: | --- |
| 64.498 s | 57.0 ms | 02:45:52.405 |
| 64.939 s | 67.5 ms | 02:45:52.834 |
| 159.571 s | 81.0 ms | 02:47:27.453 |

Spacing was 0.441 s and 94.633 s. Before: 49,869 replays, rollover 32, 70,594 `AER:` lines. After: 23 replays, rollover 32, 72,394 `AER:` lines. The replay counter rolled.

### default-c

Started 02:51:24 with `display_active` Disabled and idle link gen 1 x16. The first in-run sample still read gen 1. The other 29 samples read gen 3 x16. All 30 samples read Disabled.

| csv t | gap | wall start |
| --- | ---: | --- |
| 61.972 s | 48.4 ms | 02:52:27.124 |
| 93.175 s | 62.6 ms | 02:52:58.314 |
| 155.686 s | 66.8 ms | 02:54:00.820 |

A 19.9 ms gap at csv t 124.471 sat between the second and third stalls. Spacing of the gaps at or above 8 ms was 31.203 s, 31.296 s, and 31.215 s. Before: 23 replays, rollover 32, 72,394 `AER:` lines. After: 19,373 replays, rollover 36, 74,192 `AER:` lines.

### exit-c

Started 02:58:03 with `display_active` Disabled and idle link gen 1 x16. The first in-run sample still read gen 1. The other 29 samples read gen 3 x16. All 30 samples read Disabled.

| csv t | gap | wall start |
| --- | ---: | --- |
| 31.187 s | 51.5 ms | 02:58:34.717 |
| 62.428 s | 62.1 ms | 02:59:05.947 |
| 124.632 s | 88.5 ms | 03:00:08.125 |
| 156.749 s | 119.8 ms | 03:00:40.211 |
| 214.637 s | 36.1 ms | 03:01:38.182 |

Spacing was 31.242 s, 62.203 s, 32.117 s, and 57.888 s. Before: 19,373 replays, rollover 36, 74,192 `AER:` lines. After: 32,336 replays, rollover 37, 75,971 `AER:` lines.

## Paired comparison

Pair A landed on the same plant, about 46.7 million pulses/s, with the display Enabled on both holds. Idle-exit was closer to Z 1.5: mean Z 1.5101 against 1.4836. In-band share was 79.8% against 74.9%, 4.9 points higher. Longest tick was 84.7 ms against 207.4 ms. Stall count was 4 against 5. Both holds stalled.

Pair B did not land on the same plant. default-b landed at 42,431,968 pulses/s. exit-b landed at 49,650,432 pulses/s. The display also changed during default-b and stayed Disabled for exit-b. Idle-exit had the higher in-band share, 97.3% against 86.4%, the shorter longest tick, 81.0 ms against 92.6 ms, and fewer stalls, 3 against 8. Mean Z was 1.4602 against 1.4647. That pair is not a matched plant comparison.

Pair C landed on the same plant, about 49.5 to 49.7 million pulses/s, with the display Disabled on both holds. In-band share was 97.0% against 97.1%. Mean Z was 1.4593 against 1.4573. Longest tick was 119.8 ms against 66.8 ms. Stall count was 5 against 3. Idle-exit did not hold steadier on this pair.

Across the three pairs, idle-exit did not win consistently. It was ahead on pair A, ahead on the unmatched pair B for in-band share and longest tick, and behind or tied on pair C. The high in-band share near 97% appeared on both default-c and exit-c, so that share belongs to the 49 million plant, not to idle-exit alone.

No further pair was added. Pair C already answers the matched question on one plant and one display state. A fourth pair would not change the recommendation.

## The 31 s and 62 s rhythm

The rhythm showed up again, including below 20 ms. Stall starts inside one hold kept a stable phase on a 31.25 s clock, and that phase differed from hold to hold:

- default-a, about 15.8 to 15.9 s
- exit-a, about 0.07 to 0.33 s
- default-b, later stalls about 17.7 to 19.8 s
- exit-b, about 8.7 to 10.0 s
- default-c, about 28.3 s
- exit-c, about 20.6 to 21.5 s, with the last stall at 16.9 s

Spacings near 31 s were common. Skipped slots near 62 s and 94 s also appeared. A few stalls came in pairs less than half a second apart. default-b had a 13.5 ms gap on the same rhythm. default-c had a 19.9 ms gap on the same rhythm. This is not one global wall-clock phase. The cause is not identified. systemd timers did not fire on a 31 s cadence during the campaign. `numad -i 15`, `smartd`, and the Turing smart-screen process were running. Those processes were left unchanged.

## Z still leans low

Mean Z sat under 1.5 on five of the six holds, from 1.4573 to 1.4836. exit-a was the exception, at 1.5101. On the 49 million plant the lean is inside the band as well: default-c in-band ticks averaged 1.4555, and exit-c in-band ticks averaged 1.4583. The light-check continuous means were Gold 1.492, Transfer 1.480, and Episode 1.481. A cheap reading of the scored window shows a parked low hold, not a lean caused only by the stalls. The cause of that park was not identified from these logs. It is left for later. No extra hold was run for it.

## Stall alignment

Stall start is the printed wall time minus the printed gap. No stall start fell within 50 ms of a temperature sample except one default-b stall, 34 ms from the nearest sample. No stall start fell within 50 ms of a 10 s link sample. The closest link sample was the first default-b stall, 95 ms before the sample.

Most stalls had no `AER:` line within 50 ms of the stall start. The exceptions were small: exit-a had 1 and 4 `AER:` lines on two stalls, default-b had 4 on one stall, default-c had 2 on one stall, and exit-c had 2 on one stall. default-a and exit-b had none. The journal lines that were not `AER:` lines were the rest of the correctable PCIe reports, `aer_ratelimit`, and a few `BadDLLP` lines. No hold journal contained a GPU `Xid`, `CmpltTO`, heartbeat loss, or uncorrectable AER.

The AER flood continued on every hold, at 353 to 395 lines/min, and did not line up with most stalls. The 1 Hz temperature samples and the 10 s link samples did not line up with the stall starts either. Pass 51 Hold B and Hold D, on the same machine with the in-run journal scan and full `nvidia-smi` dump off, stayed under 2 ms. This campaign used the lighter monitor and every hold stalled, with longest ticks from 28 ms to 207 ms. Writing the CSV on the 1 TB drive was also true of those Pass 51 holds, so the CSV path alone does not explain the difference. The cause of these 20–207 ms stalls is not identified.

## Campaign end

The campaign ran from 02:13:39 to 03:03:57. Every logged run ended rc=0. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. No run stopped for temperature.

At 03:11 the driver still matched at 595.112.13. The card was at 34 °C, idle, `display_active` Disabled, idle link gen 1 x16. No `gputronic` process was running. MPS was not running. `main` stays at `554066f`. This branch is not merged.

## Plain answers

Idle-exit does not hold steadier than the default on matched holds with the lighter monitoring. Pair A favoured idle-exit. Pair C, the clean same-plant pair, did not.

Idle-exit should not be promoted to the default from this measurement. Promotion waits for Ben. Idle-exit stays a test switch.

The lighter monitoring did not keep every hold free of stalls over 20 ms. Every hold stalled. The longest ticks were 28 ms to 207 ms. Pass 51's clean Hold B result did not repeat on this campaign.
