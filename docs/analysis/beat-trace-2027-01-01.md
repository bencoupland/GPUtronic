# Beat trace, 2027-01-01

Fifty-third pass. Branch `test-results/2027-01-01_beat-trace`, started from `main` at `623b47c`. Code `e5dbfd7` adds an off-by-default beat tracer and prints the control-thread tid when `GPUTRONIC_BEAT_TRACE=1`. The compiled law is unchanged. Idle-exit stayed off. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_beat-trace/`.

Every number below was measured on the RTX 5080. Nothing in this note is modelled. Where a sentence is an inference from those measurements, it says so.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. MPS stayed off. The control thread stayed unpinned. Gain, slew, and unwind env vars were unset. Holds used the full-pipe plant: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_WORK_LOAD=1`, target Z 1.5. Command: `./build/gputronic_gold run 300 1.5`.

The machine was on the 2026-12-30 17:01 boot. At 13:19:42 the die was 45 °C, `display_active` read Enabled, and the idle link read gen 3 x16. This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss. Correctable replay and `AER:` counts were already high. Those counts are logged only.

`make host-check` printed `host-check PASS` and `beat-trace self-test PASS` before the first GPU run, and again after Hold F. Gold printed `pulse_local=1`, `ctrl_cache=1`, `Kp=1.000`, `Ki=1.5000`, and `i_unwind=3.0000`.

Link rules followed the Pass 50 gen 3 resume. A stop would have been a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C. None of those fired. This seat issued no display-blanking command, and made no driver, BIOS, link, or kernel-parameter change.

## Clocks and the prediction reference

Hold time is `CLOCK_MONOTONIC` minus the Gold `[CLOCK] when=start` monotonic stamp. Predicted beats are `k * 31.25 s` on that clock. A stall is on the grid when its start is within 2.0 s of a predicted beat. CSV `time_s` was scored after the hold. On these holds the CSV stall times and the hold-clock stall starts agreed within a few milliseconds.

The tracer uses `CLOCK_MONOTONIC` and records `CLOCK_REALTIME` beside it. `offset_s = CLOCK_REALTIME - CLOCK_MONOTONIC` stayed `1798675291.07754` from campaign start through Hold G. ftrace has no `trace_clock` on this pass, because ftrace was not used.

Gold prints `[CLOCK]` at start and at stop. A calibrated gap over 20 ms prints `[STALL]` with both clocks. Stall start is the printed resume time minus the printed gap.

## What the tracer could see

`sudo -n` failed: a password is required. `/sys/kernel/tracing` is root-only. `perf_event_paranoid` is 4. No kernel parameter was changed. The pass therefore used a userspace tracer, `scripts/beat_trace.py`, reading `/proc`.

Skipped, and named in the trace metadata:

- ftrace, including `sched_switch`, `sched_wakeup`, `sched_process_exec`, hrtimer, and workqueue events
- perf
- `timer_list` and `sched_debug`

Kept, from unprivileged `/proc` and sysfs:

- control-thread state, CPU, and `wchan`, plus the other Gold threads
- `/proc/interrupts` deltas for the NVIDIA IRQs and the PCIe/AER IRQs
- GPU, audio, and root-port AER sysfs counters, and the sampled link state
- `/proc/diskstats` for `sda` and `nvme0n1`
- cpufreq and cpuidle counters at the window edges
- new processes, by walking `/proc`

The tracer was asked for a 2 ms sample. Each sample reads `/proc` for every Gold thread, so the achieved interval was about 72 ms on Hold B and about 67 ms on Hold E. A wait shorter than that interval can be missed. The waits that were caught are still direct observations.

`GPUTRONIC_BEAT_TRACE=1` prints `[BEAT] tid=` once, after `[CLOCK] when=start`. Unset or `0` leaves that print off. Any other set value prints `[WARN]` and stays off. Holds A, C, D, F, and G left the switch unset and printed no `[BEAT]` line.

## Light checks

The light checks used the Pass 52 monitor. In-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode. All three gates passed. All three stopped cleanly. `display_active` stayed Enabled. The idle link stayed gen 3 x16.

| Check | CHECK mean | Continuous mean | In-band share | Dyno R² | Free-run | Admission | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Gold | 1.489 | 1.488 | 62.2% | 0.9999 | 317,541,356 pulses/s | 1 | PASS |
| Transfer | 1.524 | 1.456 | 42.4% | 0.9968 | 259,101.9 | 1 | PASS |
| Episode | 1.546 | 1.497 | 59.4% | 0.8512 | 694,401.6 | 1 | PASS |

Beside Pass 52: Gold in band 77.8%, Transfer 80.0%, Episode 56.4%, Gold free-run 272,929,251 pulses/s. Beside Pass 51: Gold in band 93.1%, Episode 91.2%, Gold free-run 331.9 million pulses/s. Gold free-run this pass sits between those two sessions. Gold and Transfer in-band share slipped again. This is a side note.

Gold closed-loop longest tick was 1,112 µs, with no stall. The score script's first GAP line is the dyno, 638 µs. Transfer closed-loop stalled once, gap 39,170 µs. Episode dyno stalled once, gap 48,330 µs. The Episode closed loop did not stall; longest tick 1,931 µs.

Before and after: Gold 45 °C to 47 °C, `AER:` lines 82,264 to 82,815. Transfer 46 °C to 48 °C, 83,113 to 83,802. Episode 46 °C to 47 °C, 84,090 to 84,765. `Xid` stayed 0.

## Holds

Holds A to F are the six holds named in the directive. Hold G is a diagnostic added after Hold F, because the traces pointed at writeback of the tick CSV. Every scored hold stopped cleanly, admitted, printed `plant=0`, and printed `integral_on_rail=0`. Scored window is 8 s to 300 s. Mean Z is against 1.5.

Two starts were thrown away and not scored. Hold B first start waited only 20 s for the Gold pid and timed out during the before snapshot. Hold E first start attached the tracer to the `timeout` pid, not Gold; that run was stopped at about 25 s. Both were restarted. The scored Hold E is the restart.

| Hold | Monitor | Trace | `rate_ref` | Mean Z | In band | Count | Longest tick | Stalls over 20 ms | On-grid gaps of 8 ms and over |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| A | Pass 52 | no | 42,849,320 | 1.4643 | 64.3% | 51.29 (46–59) | 140.9 ms | 4 | 5 |
| B | Pass 52 | yes | 44,210,104 | 1.4868 | 69.7% | 52.50 (46–61) | 229.1 ms | 4 | 4 |
| C | Pass 51 Hold B | no | 45,189,140 | 1.4771 | 81.0% | 53.51 (48–59) | 100.5 ms | 4 | 4 |
| D | none in run | no | 43,928,020 | 1.4634 | 70.2% | 52.44 (47–59) | 102.0 ms | 6 | 2 |
| E | none in run | yes | 45,081,108 | 1.4710 | 86.9% | 53.68 (48–60) | 115.0 ms | 1 | 0 |
| F | Pass 52 | no | 41,078,824 | 1.4676 | 74.2% | 49.17 (44–57) | 103.2 ms | 6 | 6 |
| G | Pass 52, CSV on tmpfs | no | 46,223,460 | 1.4855 | 78.6% | 55.85 (53–65) | 1.6 ms | 0 | 0 |

Hold A also had a 20.0 ms gap at CSV t 124.545, on the beat. Hold D had one further gap of 8 ms or more that was not over 20 ms.

`display_active` stayed Enabled on every hold where it was sampled. Hold C used the reconstructed Pass 51 script, which does not sample `display_active`. After Hold C the display read Enabled. Idle link at the start of A, B, E, F, and G read gen 3 x16. Hold C and Hold D started with the idle link at gen 2 x16. Under load the busy samples read gen 3. After Hold E the idle link read gen 2. Correctable counts did not stop a run. No hold printed `Xid`.

Temperature: A 46 °C to 46 °C, peak 62. B 43 to 46, peak 62. C 43 to 50, peak 63. D 43 to 46, no in-run sample, started below 45 °C. E 42 to 46, no in-run sample, started below 45 °C. F 43 to 46, peak 62. G 42 to 45, peak 63.

Journal `AER:` lines, where the Pass 52 monitor dumped the run window: A 1,989, B 1,965, F 1,940, G 1,936. Holds C, D, and E did not use that dump. Snapshot `AER:` line counts rose on every hold: A 85,450 to 87,723, B 88,591 to 90,830, C 91,624 to 93,862, D 94,610 to 96,857, E 98,791 to 101,108, F 102,287 to 104,591, G 105,922 to 108,207.

### Hold A, untraced Pass 52 monitor

Started 13:30:25. The beat was still there. CSV stalls at 30.849, 62.010, 218.613, and 249.622 s, all within 0.5 s of a beat. Longest tick 140.9 ms. Tick CSV 579,860,481 bytes, written under the worktree on `/dev/sda1`.

### Hold B, traced, same monitor

Started 13:39:09. Tracer pid matched Gold. Control-thread tid 293914. Samples 4,302. Tracer CPU time 291.22 s over 300.23 s of wall time. Four stalls, all on the beat, at CSV 62.516, 125.089, 187.377, and 249.632 s. Longest tick 229.1 ms. Tracing did not hide the stalls. The longest tick was longer than Hold A's.

On every stall the control thread was in D state:

| Stall start | Gap | CPU | `wchan` |
| --- | ---: | ---: | --- |
| 62.515 s | 75.9 ms | 79 | `folio_wait_bit_common` |
| 125.088 s | 65.3 ms | 26 | `folio_wait_bit_common` |
| 187.375 s | 229.1 ms | 70 | `folio_wait_bit_common` |
| 249.631 s | 150.1 ms | 26 | `do_get_write_access` |

Clean beat windows had no D-state sample. Halfway windows had no D-state sample. The control thread migrated across CPUs 26, 28, 35, 40, 41, 70, 72, and 79. It was not stuck on one CPU.

Each beat window wrote 104,512 to 107,984 sectors to `sda`, about 53.5 to 55.3 MB. Each halfway window wrote 0 sectors to `sda`. The write happened on clean beats as well as stalled beats.

NVIDIA IRQ deltas across a 4 s beat window were about 60 on IRQ 91 and about 479 on IRQ 93. Halfway windows, half as long, were about half those counts. Root-port AER IRQ 33 deltas sat near 400 to 480 on the beat windows. Stalled beats did not stand out from clean beats.

Process starts outside the windows: 1,339. Most had an empty command line. The named ones were mostly `sleep 1`, `sleep 10`, and `sleep 20` from the monitor. Those starts do not mark the stalled beats.

### Hold C, Pass 51 Hold B monitoring

The Pass 51 script was not in git. Hold C reused the Pass 51 shape from the 1 TB drive: before-and-after fault checks, a 1 Hz temperature guard, a link sample every 10 s, and no in-run journal scan or full `nvidia-smi` dump. The reconstruction stamps events with `date +%s.%N`, as Pass 51 did. It does not sample `display_active`. Commands are in `hold-c-pass51.sh` in the log directory.

Started 13:47:31. Four stalls, all on the beat, at CSV 30.618, 61.853, 218.191, and 249.730 s. Longest tick 100.5 ms. Pass 51 Hold B monitoring did not keep this hold clean today.

### Hold D, no in-run monitoring

Started 13:55:48, die 43 °C. Before-and-after checks and the run timeout only. Six stalls over 20 ms. Two sat on the grid, CSV 30.587 and 61.911 s. Four sat off the grid, CSV 67.118, 98.222, 129.431, and 223.067 s, each about 4.3 to 4.6 s after the nearest beat. The 67 / 98 / 129 cluster is a rhythm near 31.2 s, shifted about 5 s from the main grid. Longest tick 102.0 ms. The stalls happen with no monitor running.

### Hold E, traced, no in-run monitoring

Both Hold C and Hold D stalled, so the traced isolation hold used the no-monitoring setup. Started 14:07:34, die 42 °C. Tracer pid matched Gold pid 310012. Control-thread tid 310029. Samples 4,592. Tracer CPU time 290.47 s.

One stall, CSV 287.935 s, 115.0 ms, 6.685 s from the nearest beat. The control thread was in D state in `folio_wait_bit_common` at 287.967 and 288.033, on CPU 73. Beat windows wrote about 103,192 to 110,520 sectors to `sda`, except the window at 281.250 s, which wrote 48 sectors. The flush that usually lands on that beat landed late, and the stall followed. Halfway windows wrote 0. Process starts outside the windows: 51, far fewer than Hold B. The off-grid window kept the thread samples. Its disk and IRQ edge counters were not recorded.

Tracing with no monitor still saw the beat disk writes, and still caught the control thread blocked in page wait. It did not hide the stall. It also did not reproduce Hold D's six stalls. One traced hold is not enough to say tracing changed the stall count.

### Hold F, second untraced control

Started 14:17:17. Six stalls, all on the grid, at CSV 32.605, 126.302, 157.466, 188.709, 219.545, and 220.095 s. The last two are a pair near 218.75 s. Longest tick 103.2 ms. The beat was still present at the end of the ordered campaign. Tracing had not removed it.

### Hold G, diagnostic, tick CSV on tmpfs

After Hold F the traces pointed at the tick CSV. Gold writes one CSV row every control tick to `results/gputronic_gold_run.csv` and calls `fflush` every 1,024 ticks. On Holds A to F that file lived on `/dev/sda1`, mounted at `/media/dad/1TB HDD`. Hold CSV sizes were 515 to 611 MB. One 31.25 s slice of those files is about 54 to 64 MB, the same size as the beat-window writes to `sda`.

Hold G ran the same compiled Gold command, with the Pass 52 monitor, and with the working directory on `/dev/shm`. The open CSV file descriptor was `/dev/shm/gputronic-hold-g/results/gputronic_gold_run.csv`. The worktree CSV was not the file Gold had open. `GPUTRONIC_NO_CSV` was unset, so the tick CSV was still written. It was written to tmpfs.

Started 14:27:20. Stopped cleanly. `rate_ref` 46,223,460. Mean Z 1.4855. In band 78.6%. Count 55.85 (53–65). Longest tick 1,637 µs. Longest gap 4,443 µs. No `[STALL]` line. No CSV gap of 8 ms or more. `display_active` stayed Enabled. Peak in-run temperature 63 °C. Journal `AER:` lines 1,936. `Xid` 0.

`/proc/diskstats` for `sda`, sampled at 1 Hz on tmpfs, rose by 1.59 MB over the hold. No 1 s sample wrote more than 1 MB. Beat windows of ±2 s wrote 0 to 0.06 MB. The 53 MB beat write was absent.

The copied CSV is 721,400,495 bytes. Gold still wrote the per-tick file. The 1 TB drive was not the writeback target.

## What the measurements say

Directly observed:

- On Holds A to F the control-tick stalls sat on a hold-local grid near 31.25 s, with skips, and with some off-grid stalls on Hold D and Hold E.
- On the traced stalls, the control thread was in D state. The wait channel was `folio_wait_bit_common` or `do_get_write_access`.
- On the traced holds, each beat window wrote about 53 to 56 MB to `sda`. Halfway windows wrote 0. Clean beats wrote that amount too.
- NVIDIA and AER IRQ rates did not separate stalled beats from clean beats.
- Monitor process starts did not separate stalled beats from clean beats.
- Holds C and D both stalled. The stalls do not need the Pass 52 monitor, and they do not need any in-run monitor.
- Hold G, with the same compiled loop and the tick CSV on tmpfs, had no stall and no 53 MB write to `sda`.

Inferred, and not separately proved:

- The 31.25 s beat is the periodic writeback of the Gold tick CSV on the 1 TB drive. The bytes match one beat of CSV growth. The write lands on the beat. The stall is the control thread blocking when that writeback, or the ext4 journal, has not finished.
- A clean beat is the same flush completing without the control thread waiting on it. The 72 ms sample can miss a short wait, so a clean beat in the trace is not proof that the thread never blocked.
- Hold D's off-grid stalls, about 4.5 s after the beat, sit near `vm.dirty_writeback_centisecs = 500`, a 5 s wakeup. Hold E's late flush and later stall fit a delayed writeback. That is a reading of the times, not a kernel trace of the writeback thread.

Still open:

- Why the period is 31.25 s. `vm.dirty_expire_centisecs` is 3000, a 30 s expiry. Later stall times fit 31.25 s better than a 30 s grid. The kernel timer that sets 31.25 s was not named. ftrace was not available to watch writeback directly.
- Why some beats stall and others only write.
- Why Pass 51 Hold B, on 2026-12-30, wrote a 691,334,360 byte tick CSV on the same 1 TB worktree path and stayed under 2 ms, longest tick 1,850 µs. Writing that CSV to this drive does not stall every hold. Today's traces still caught today's stalls in that writeback path, and today's tmpfs hold did not stall. The CSV write is the stall path seen today. It is not yet a rule that covers Pass 51.

## Tracing cost and the monitor

Hold B used 291 CPU-seconds of tracer time. Hold E used 290. The tracer kept its samples in memory and wrote the kept windows after the hold. It did not hide the beat on Hold B. Hold F, after both traced holds, still stalled on the grid.

`scripts/campaign_monitor.sh` was left as Pass 52 wrote it. Each log line still starts a `python3` process to read the clocks. The traces do not point at that cost as the stall cause. Holds C and D stalled without that script. If a later pass wants a lighter stamp, one long-running process, or bash builtins, would avoid the per-line `python3` start. That change is not required to explain today's stalls.

## Answers

What is running at the 31.25 s beat: on the traced holds, a write of about 53 to 56 MB to the 1 TB drive. The stalled beats differ from the clean beats in the control thread: on the stalled beats the thread was in D state, waiting in `folio_wait_bit_common` or `do_get_write_access`. The clean beats wrote the same volume and showed no D-state sample.

The stalls happened with Pass 51 Hold B monitoring, and with no monitoring at all.

Tracing did not hide the beat. Hold B still stalled four times, and the longest tick was 229 ms. Tracing cost about one CPU for the whole hold, and the sample interval was about 67 to 72 ms rather than 2 ms. Hold E had one stall. That is fewer than Hold D, and it is one hold.

For the next campaign I would keep the Pass 52 monitor. The stalls today are not the monitor. I would not change the control law from this pass. Before treating the tick CSV as settled, I would repeat one hold with the CSV on the 1 TB drive and one hold with the CSV on tmpfs, or with `GPUTRONIC_NO_CSV=1`, on the same boot. Pass 51 Hold B is the reason that repeat is still worth doing. The law, idle-exit, and the low mean Z stay for a later pass.

`main` stays `623b47c`. This branch is not merged.
