# Nineteenth pass, 2026-11-30

Measured on the RTX 5080. The question was whether CUPTI PM Sampling can stand in for `total_work_pulses` as an 8 ms work sensor. Against the bar in item 9, the verdict is **Not usable**.

The directive file stays `docs/directives/nineteenth-pass-2026-11-29.md`. The run was 2026-11-30, so the branch, the log directory, and this report use that date. The branch is `test-results/2026-11-30_nineteenth-pass`, built in `/tmp/gputronic-nineteenth` from the eighteenth-pass simulator commit `e8f4083`, plus the docs commit `e05af24`. Nothing from this pass is on `main`. `src/gputronic_law.c` and `src/gputronic_sim.c` match `e8f4083`. Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, and the compiled clamp were left as they are. No sleep switch was added. The redesign, the actuator-yield pass, and the sixteenth measurement were not started.

Logs are outside git, at `/media/dad/1TB HDD/GPUtronic-logs/2026-11-30_nineteenth-pass/`. The ceiling is under `ceiling/`. The tracking campaign is under `track/` (57 runs). The lab checkout `/media/dad/1TB HDD/GPUtronic` stayed a clean `main` at `30596bd`.

## Verdict

Item 9, as written: "Sensor" if, with shed blocks exiting or sleeping, at the 8 ms window and in every repeat, correlation with the matching ground truth is at least 0.95, the tracking-error SD of Z is no more than the pulse-based `z_raw` SD at the same window, lag is no more than one window, and one frozen device-peak reference serves the compute and memory workloads. "Proxy" if it tracks but misses one of those. "Not usable" otherwise.

More than one clause fails, so Proxy is the wrong word for the bar as written.

1. One linear map, fit on the held-out probe and frozen, does not turn instruction Z into pulse Z. The fit is `z_pulse = -0.548166 * Z_inst_cal + 2.193268`, R² 0.071, residual SD 0.085 against `z_raw` SD 0.089. On the closed-loop confirms the mapped error SD (mean 0.086) does not come in under `z_raw` SD (mean 0.090). On the open-loop sweeps the same negative slope makes the error larger than `z_raw` SD (about 1.12 against 0.72 on sweep-exit).
2. One device-peak reference does not serve both workloads. On the memory stream, `Z_mem` is about 0.98–1.00 and `Z_inst` is about 50–53. On the compute kernel, `Z_inst` is about 1.3–1.5 and `Z_mem` is about 36 on the low plant group and about 78–1200 on the high plant group.
3. At 8 ms on the closed loop, correlation of instruction rate with counted work is 0.82–0.90 on the default confirms, not 0.95 in every repeat. The 0.95 line is reached at 128 ms for counted work (minimum 0.988 on those five), and at 32 ms for the accumulator, the ramp, and the live exit prefix, while one default-confirm repeat at 32 ms is 0.947.
4. The closed-loop exit load step was not fully scored. On every `GPUTRONIC_IDLE_EXIT=1` confirm the control thread stayed inside the last host spawn for 56–65 s. The 8 ms pulse window stops updating there. The load step and the return have no live pulse windows on three of the five repeats, and only a short scrap on the other two.
5. A controller that reads the decoded stream is late. Median delivery delay is about 110 ms with shed blocks exited and about 150–165 ms while they spin. Cross-correlation lag of instructions against counted work is 0 ms wherever that correlation is positive. The written lag test is the cross-correlation, and that part passes. The delivery delay is the control-usability fact beside it.

What did hold, and what a later directive can use:

- With shed blocks exiting, and the scale held at 1.0, the open-loop sweep matches pulse Z with no map. Whole-run 8 ms correlation is 0.996–0.999 on all five repeats, lag 0.00 ms, and `Z_inst` SD equals `z_raw` SD (0.699 against 0.700 on r1, 0.751 against 0.751 on r5). The level matches: on r1 at 30 SMs, instruction Z is 2.673 and pulse Z is 2.674. Inside one hold the correlation is lower (0.82–0.92 at 82 SMs, 0.53–0.70 at 30 SMs). The 0.996 figure is the three plateaus.
- At 128 ms, instructions track counted work (correlation at least 0.975 wherever the series exists, lag 0) and do not track completions when the round count changes.
- `sm__cycles_active.sum` falls with the commanded count only when shed blocks return. Spin and quiet keep the cycle rate flat. Quiet adds shed instructions (shed fraction about 0.43 at 30 SMs, against about 0.33 for the default spin).
- On the live closed-loop exit prefix, early-hold instruction Z matches `z_raw` (r1: 1.483 against 1.482). The spinning confirm reads about 1.30 against about 1.48, because the shed blocks still issue.
- Memory percent tracks the bytes the streaming program moved (correlation 0.999 across 15 runs). The instruction rate on that kernel is far below the FMA peak.

No final combination of the two Zs was picked.

## Item 9, yes or no

| Criterion | Result |
| --- | --- |
| Branch from `e8f4083`, nothing on `main`, no force-push | Yes. Branch `test-results/2026-11-30_nineteenth-pass`. `main` stayed `30596bd`. `controller-fixes` stayed `75f4055`. |
| Law and simulator match `e8f4083`; host-check and sim-check print the eighteenth checksums; Gold with new switches unset keeps the old shape | Yes. Diff of `src/gputronic_law.c`, `src/gputronic_sim.c`, and `include/gputronic_law.h` against `e8f4083` is empty. Checks are in the last section. `GPUTRONIC_IDLE_SLEEP` was not added, so there is no new Gold switch. |
| Permission recorded | Yes. `RmProfilingAdminOnly` is 1. A normal user gets `setConfig=26 CUPTI_ERROR_HARDWARE_BUSY`. The sampler ran as root. The module option was not changed. |
| Metric names from the device | Yes. Chip `GB203`. One pass, `config_bytes=2008`. Names below. |
| Ceiling measured | Yes. The written clean bar (overflow 0 and zero merged samples in every repeat) is unmet at every interval. 50 µs is the shortest interval that returned the whole timeline. |
| Schema reported, no final law | Yes. |
| Tracking scored at 1, 8, 32, and 128 ms, five repeats | Yes, with the holes named below. 1 ms pulse correlation exists only on the accumulator runs. The exit load step is the live prefix only. |
| Spin measured | Yes, for spin, quiet, and exit. Sleep was not added: spin, quiet, and exit already separated on the open-loop sweep. |
| Verdict against the written bar | Not usable. The argued reading is above. |
| No later pass started | Yes. |

## Inventory and permission

Read on 2026-11-30, before the module option was left alone, and again while writing this note.

- Driver 595.99.02. `nvidia-smi` reports CUDA Version 13.2. The toolkit used to build is CUDA 12.8 (`nvcc` build `cuda_12.8.r12.8`). CUPTI API version is 26 (`CUPTI_API_VERSION` in the 12.8 headers).
- Product NVIDIA GeForce RTX 5080. UUID `GPU-acf8245c-91d0-b816-f037-7c6e4e2f65bf`. VBIOS 98.03.6C.00.6D. Compute capability 12.0. CUPTI chip string `GB203`, on every sampling meta file.
- `RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`. Still 1 at the end. No NVIDIA module file was edited. The display session was not restarted.
- A normal-user start of `build/pmsample`, this session, printed `setConfig=26 CUPTI_ERROR_HARDWARE_BUSY` and exited 1. `cuptiPmSamplingEnable` returning success is not permission. Root is what programs the counters. The sampler process was the only thing run with elevated rights.
- The device was not offering a per-SM series in the metric set that was configured. The names used are whole-chip `.sum` rollups. No per-SM sampler was built.

Xorg holds `/dev/nvidia0` on a 60 Hz desktop. Idle DRAM and instruction bursts at about 16.7 ms belong to that refresh. They are not the workload.

## Sampler

`tests/pmsample.cu`, target `make pmsample`. It is a separate process. It is not linked into Gold, and Gold has no `GPUTRONIC_PM_SAMPLE` hook. The kernel was not instrumented to build the sensor. `total_work_pulses`, and the T11 tally when that switch is on, stay the ground truth.

Trigger mode `CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL`, append `KEEP_OLDEST`. Default hardware buffer 512 MiB. Counter-data image 124,201,372 bytes on every ceiling run. One pass, `numOfPasses=1`, `config_bytes=2008`.

Metrics, the names the device accepted together:

- `sm__inst_issued.sum`. Treated as a count of warp instructions over the sample. The rate is the sum divided by the sample duration. On the FMA peak that is 8.9099×10^11 instructions/s. Counted work on the same window is 5.2175×10^13 ops/s, about 59 FLOP per instruction, next to 64 for one warp FFMA. At about 8.6×10^11 instructions/s, 82 SMs, and 2835 MHz, that is about 3.7 warp instructions per clock per SM.
- `sm__cycles_active.sum`. Same treatment: sum divided by duration. This is the SM-busy trace.
- `dram__throughput.sum.pct_of_peak_sustained_elapsed`. Already a percent of the device's own sustained peak. The window value is a duration-weighted average. It is not divided by duration again.

`gpu__time_duration.sum` is not in the set. `profiler__pmsampler_merged_samples` was not passed to `SetConfig`. The merged-sample column in the tables below is `wide_after_first`: a sample whose duration exceeds the interval by more than 20 percent, after the opening sample. The opening sample is always about 0.40–0.53 s (1.055 s on the 2 GiB retry) and is excluded from that count. Meta `overflow_decodes` and `overflow_samples` stay 0 when `cuptiPmSamplingDecodeData` fails, because the failed call returns before those counters increment. The stderr line is the overflow record.

Order that worked: start the sampler with `--seconds 0`, wait until it prints `sampling`, start the workload, then SIGTERM the sampler. Putting setup inside Gold made the 100 µs pair window open about 26 s late.

Alignment uses `CLOCK_REALTIME`. CUPTI `end` timestamps and Gold's `wall_s` are that clock. Across 42 Gold runs, Gold wall minus schedule time minus the `[LOAD]` wall is median 0.103 ms (range 0.039–0.157 ms). `%globaltimer` is not that clock. Delivery delay below is host decode time after the sample end. It is not the cross-correlation lag.

## Sampling ceiling

Primary load, `sched/confirm.sched`, sha256 `0498ade875eee6cf34fd4b097da7d04a8be4d2657ee8d68fe88bc0a2764a1b66` (the fifteenth-pass file). Five repeats, interleaved with the sampler-off runs. Summary mode. Hardware buffer 512 MiB except one 2 GiB retry. Full-pipe settings: acc 32, rounds 512, 512 threads, `GPUTRONIC_ICLAMP_SMS=15`, target 1.5, launch 82. Die max 70 °C. Peak board power 260.68 W. Of 1,596 temperature samples above 150 W, 1,554 read 2835 MHz. No 83 °C stop.

Duration coverage is the sum of sample durations divided by the timestamp span. Count ratio is the number of samples divided by span/interval. A long opening sample lowers the count ratio while the duration coverage can still be 1. `wide_after_first` is the merged-sample stand-in.

| Interval | Duration coverage | Count ratio | wide_after_first (r1..r5) | Gaps | Max gap | Decode |
| --- | --- | --- | --- | --- | --- | --- |
| 100 µs | 1.000 | 0.995 | 4, 3, 2, 1, 0 | 19 | under 1 ms | finished, overflow 0 |
| 50 µs | 1.000 | 0.994–0.995 | 1, 2, 0, 1, 1 | 19 | under 1 ms | finished, overflow 0 |
| 20 µs | 0.829–0.852 | 0.824–0.846 | 0, 0, 0, 1, 1 | 399–413 | 67–78 ms | finished, overflow 0 |
| 10 µs | 0.348–0.358 | 0.343–0.351 | 0, 0, 0, 0, 0 | 333–340 | 190–209 ms | finished, overflow 0 |
| 5 µs | span 1.6–1.9 s | — | 0 | 5–6 | 291–319 ms | `CUPTI_ERROR_OUT_OF_MEMORY`, stderr `overflow=1` |
| 2 µs | span about 0.5 s | — | 0 | 1 | about 40 ms | same out-of-memory |
| 1 µs | span about 0.4 s | — | 0 | 0 | 0 | same, 8192 samples then the decode fails |
| 500 ns | span 0.41 s | — | 0 | 0 | 0 | `setConfig` accepted the interval; decode then out of memory, stderr `overflow=1` |

The 2 GiB buffer at 100 µs, one run, still had `wide_after_first=2` and an opening sample of 1.055 s. It did not move the ceiling.

`rate_ref` on the 42 ceiling Gold runs, sampler on or off, runs from 47.371 million to 49.451 million pulses/s, plus the one mid value 48.824 million on r4 at 50 µs. Sampler-on and sampler-off sit in the same two clusters. This pass does not name a cause for that step. The same split appears in the tracking tables and is labelled there by `rate_ref`.

The practical interval for a full timeline is 50 µs. A later full-CSV probe at 50 µs returned `host_s=79.508`, duration ratio 0.9990. The tracking campaign used 50 µs and wrote full CSV. Summary-mode ceiling logs are not tracking traces. The written bar, overflow 0 and zero merged samples in every repeat, is unmet at 50 µs because `wide_after_first` is 1, 2, 0, 1, 1. At 100 µs it is 4, 3, 2, 1, 0.

Host decode on a finished 50 µs run is on the order of 600–700 decode calls over about 79 s of CPU time in `decode_cpu_ns` (r1: 673 calls, 79.42 s). That CPU time is why the delivery delay below is tens to hundreds of milliseconds.

## Schema and references

`Z = rate_ref / rate`. Z of 1 is the reference. Z above 1 means the rate is below the reference.

Per window, raw and after the same 0.70/0.30 EMA Gold uses:

- `Z_inst = R_inst_ref / R_inst`, from `sm__inst_issued.sum` divided by duration.
- `Z_mem = R_mem_ref / R_mem`, from the DRAM percent. The reference for the device-peak form is the measured percent below, not 100, because the streaming kernel did not sit at 100.
- SM-busy logged beside them as `sm__cycles_active.sum` divided by duration.

The 8 ms windows are Gold's own closes. `GPUTRONIC_TRACE_BIN_US=1000`, so the file named `gputronic_gold_loadfile_10ms.csv` is one row per millisecond. `win_pulses` changes about every 8.00 ms. A window is kept when successive change marks are 6–12 ms apart. Pulse rate is `win_pulses / 0.008`. Counted work is that rate times rounds times 2048. Rounds follow `gold_scaled_rounds`: `(512 * scale_milli + 500) / 1000`, so scale 1.2 is 614 and scale 0.8 is 410. Rebuilding `rate_ema` as the 0.70/0.30 mix of `win_pulses / 0.008` matches the logged `rate_ema` with median relative error +0.36% to +0.41% on the kept windows. The first row at t = 0 is a partial window and is not scored. High-group runs drop windows (r5 confirm: 6,766 kept of 7,597 marks, 830 gaps longer than 12 ms, max 120 ms; r4 sweep: 3,766 kept, 507 long gaps, max 208 ms). Kept windows still match `rate_ema`. No cause is assigned to the drops.

**Device-peak instructions.** One run of the fifteenth-pass counted-FMA ceiling workload (acc 32, 2048 rounds, 256 threads, 82 SMs), window t = 5..25 s, duration-weighted. `rate_ref` 12,365,985 pulses/s. Instructions 8.9099×10^11/s. Cycles 2.2870×10^11/s. DRAM 1.194%. Pulse rate 1.2439×10^7/s. Counted ops 5.2175×10^13/s, which is 52.175 TFLOPS by the pulse formula. This run did not use the T11 counter. The fifteenth-pass report's 53.19 TFLOPS is that other hold and was not copied in as `R_inst_ref`. The pre-window on the same run (−2.2..−1.3 s) is 8.9075×10^11 instructions/s, so the hold matches its own calibration. n = 2,486 windows. Logged Z 0.9984 at 82 SMs. Its cycle rate sits with the low plant group. That is reported and not explained.

**Calibrated instructions.** Per run, the sustained full-width pre-window −2.2..−1.3 s, coverage 0.90 s, the way Gold sets `rate_ref`. The probe's value is 8.6161×10^11 instructions/s at Gold `rate_ref` 47,547,176. Sweep 82-SM holds (t = 3..12 s), split by `rate_ref` and not mixed:

| Run | rate_ref | Hold inst/s | Pre-window inst/s | DRAM % |
| --- | --- | --- | --- | --- |
| r1 sweep | 47.371e6 | 8.6108e11 | 8.6035e11 | 1.367 |
| r2 sweep | 47.589e6 | 8.6088e11 | 8.6182e11 | 1.361 |
| r3 sweep | 47.419e6 | 8.5868e11 | 8.5891e11 | 1.361 |
| r4 sweep | 49.356e6 | 8.8820e11 | 8.9322e11 | 0.056 |
| r5 sweep | 49.355e6 | 8.8939e11 | 8.9292e11 | 0.053 |

Low-group median 8.6088×10^11 (n = 3). High-group median 8.8880×10^11 (n = 2). Each run's pre-window matches that run's later 82-SM hold within about half a percent. The two groups also differ in DRAM percent on this compute kernel (about 1.36 against about 0.05). No boundary between "rounds 1–3" and "rounds 4–5" is exact, and no cause is named. Later tables label each repeat by `rate_ref`.

**Device-peak memory.** Five full-width streaming runs (item 6, 512 MiB, 82 SMs). Body means, DRAM percent above 10, trim 300 ms: 81.209, 81.364, 81.031, 82.828, 82.181. The median, 81.364, is the frozen `R_mem_ref`. The directive asked for one measurement. Five were taken. The median is what was frozen. Within a low-group body the DRAM SD is about 17 points. The means still track bytes.

Bytes against DRAM percent, 15 streaming runs: correlation 0.9990. `dram_pct / (bytes/s)` mean 1.048×10^−10, SD 1.73×10^−12, range 1.019×10^−10 to 1.095×10^−10. One hundred percent of the metric would be about 9.13×10^11 to 9.81×10^11 B/s on that ratio. The mb82 body bytes (7.82×10^11 B/s) divided by 0.81364 is 9.61×10^11 B/s. `dram__bytes` is an ncu counter and is not a PM sampling metric. The percent is what was sampled.

## Tracking

Probe excluded from the scored confirms. The probe is the held-out map, t = 2..73 s, n = 8,811 windows. Correlation of instructions with counted work 0.827. Correlation with pulses 0.244. The frozen smoothed map is the line in the verdict. Raw, unsmoothed, slope is −0.102 and R² is 0.0075. Scored runs do not refit it.

The sign is the closed loop. On the probe's early hold, pulse Z is 1.483, instruction Z (EMA, calibrated) is 1.297, instructions 6.644×10^11/s, pulse rate 3.222×10^7/s, about 55 SMs. On the load, pulse Z is 1.592, instruction Z is 1.212, instructions 7.114×10^11/s, pulse rate 3.001×10^7/s, about 62 SMs. Pulse Z stays near the target while instructions rise with the rounds, so instruction Z falls. A line through those two Zs has the wrong slope because they are not the same variable.

Schedules: confirm sha256 as above. Ramp `sched/ramp60-cl.sched` sha256 `09af8d8c45a19fae6e1ed500407dc1437a7c5171ffde6ae15c180f48fdb02e3e`. Open sweep `track/sched/opensweep.sched` sha256 `406dbdbf82d678e547ed0a2642a47b8043a8e55ac08c184f614b45f4bea39c9b` (82 SMs, then 56, then 30, scale fixed at 1.0). Five interleaved repeats. Settings match the eighteenth primary case.

Correlation below is instruction rate against that ground truth. Lag of counted work against instructions is 0.00 ms at 8, 32, and 128 ms wherever the correlation is positive. A lag of several seconds on the pulse column at 128 ms is the search walking to its limit on an anti-correlated pair. It is not a delay. 1 ms completions were not logged except on the accumulator runs.

**Default confirm, shed blocks spinning.** Five repeats. `rate_ref` 47.462, 47.524, 47.534, 47.630, 49.389 million.

| Window | inst vs counted | inst vs pulses | z_raw SD | Z_inst SD | mapped error SD |
| --- | --- | --- | --- | --- | --- |
| 8 ms | mean 0.844, min 0.824, max 0.901 | mean 0.143, min −0.311 | 0.090 | 0.042 (EMA) | 0.086 |
| 32 ms | mean 0.951, min 0.947, max 0.962 | negative | 0.088 | 0.046 | 0.084 |
| 128 ms | mean 0.992, min 0.988, max 0.995 | mean −0.574 | 0.084 | 0.035 | 0.075 |

At 128 ms, all five counted-work correlations are at least 0.95 and the lag is 0. At 8 ms none of them is. The mapped error does not beat `z_raw`. Parameter-free, `sd(Z_inst − z_raw)` is about 0.109 and the mean bias is about −0.26 (instruction Z reads about 1.30 while `z_raw` is about 1.48).

**Quiet confirm.** 8 ms counted mean 0.814 (min 0.791). 32 ms 0.911 (min 0.902). 128 ms 0.976 (min 0.955). Pulse correlation at 128 ms is about −0.57. Quiet does not make the instruction series a cleaner sensor of this workload. Shed blocks issue more, so instruction Z sits further below pulse Z (mean bias about −0.32).

**Exit confirm.** These correlations are the live prefix only. Window counts are 966–1,785, against about 8,800 on a spinning confirm. 8 ms counted mean 0.841 (min 0.806, max 0.895). 32 ms mean 0.951 (min 0.930). 128 ms mean 0.988 (min 0.975), lag 0. Pulse correlation is unstable because the series is short. Do not read this table as a score of the 1.2 hold. The early-hold levels, which are fully covered, are in the spin section. The stall that froze the rest is its own section.

**Accumulator confirm** (`GPUTRONIC_SM_ACCUM=1`, counted work from `d_ops_cuda`, not the rounds formula). 8 ms counted mean 0.653 (min 0.169 on r4, max 0.852). 32 ms mean 0.962 (min 0.955). 128 ms mean 0.992 (min 0.986). At 1 ms, correlation of instructions with ops is 0.04–0.18, lag −1 ms, peak cross-correlation at most 0.37. Early-hold ops/formula is 1.000–1.007. r2's early SD is 0.225; the other four are about 0.02–0.035. The run is kept. The 8 ms dip on r4 is one repeat: at 32 ms that same run is with the group. DRAM on the low accumulator group is still about 1.35%, and on the high group about 0.05%, the same split as the runs without the tally. The tally's mapped writes do not dominate the DRAM signal. `rate_ref` on the low accumulator rounds is 46.41–46.71 million, a bit under the non-accumulator low cluster. r5 accumulator is 48.26 million, between the clusters.

**Ramp**, scale moving, t = 2..128 s. 8 ms counted mean 0.904 (min 0.870, one repeat 0.955). 32 ms 0.971 (min 0.962). 128 ms 0.996 (min 0.994). Pulse correlation is about 0 at 8 ms and −0.47 at 128 ms. Instructions follow counted work while the rounds move.

**Open-loop sweep, scale fixed, so pulses and counted work are the same signal.** Default spin, whole run, including the three counts: 8 ms correlation mean 0.994 (min 0.991), 32 ms 0.999, 128 ms 1.000, lag 0. `Z_inst` SD across the sweep is 0.33 against `z_raw` SD 0.72, because shed instructions keep instruction Z from rising as far as pulse Z. The mapped error using the probe slope is about 0.90, larger than `z_raw` SD. The 0.994 is the three plateaus. Inside an 82-SM hold, `z_raw` SD is about 0.023 and instruction-Z SD is about 0.022.

**Sweep, quiet.** 8 ms correlation mean 0.988 (min 0.982). `Z_inst` SD 0.22 against `z_raw` SD 0.69.

**Sweep, exit.** 8 ms correlation mean 0.997 (min 0.996, max 0.999) on every repeat, lag 0.00 ms. 32 ms minimum 0.9994. 128 ms 1.000. `Z_inst` EMA SD equals `z_raw` SD. Parameter-free `sd(Z_inst − z_raw)` is 0.015–0.020 against `z_raw` SD 0.70–0.75, mean difference about 0. The 1 ms paint of each 8 ms window gives lag −2 to −1 ms and peak correlation 0.96–0.997. That is the clean fixed-scale result with shed blocks exiting.

Within one hold on sweep-exit, 8 ms, the correlation is the noise, not the steps:

| Repeat | 82 SMs, n, corr, inst fractional SD, pulse fractional SD | 30 SMs |
| --- | --- | --- |
| r1 | 1118, 0.832, 0.052, 0.054 | 1118, 0.694, 0.043, 0.053 |
| r2 | 1117, 0.822, 0.050, 0.053 | 1121, 0.699, 0.042, 0.053 |
| r3 | 1119, 0.843, 0.052, 0.057 | 1121, 0.671, 0.041, 0.054 |
| r4 | 812, 0.916, 0.023, 0.024 | 1093, 0.568, 0.017, 0.027 |
| r5 | 792, 0.921, 0.023, 0.026 | 1101, 0.527, 0.016, 0.025 |

Noise on the early hold (3–14 s), one sample per 8 ms window. Default confirm: `z_raw` SD mean 0.033 (min 0.018, max 0.039), instruction-Z EMA SD mean 0.025. Exit is similar (0.033 against 0.030). Sweep at 82 SMs: 0.024 against 0.022. `Z_mem` raw SD on these compute holds is 9–28, because a DRAM percent near 1, or near 0.05, is a noisy denominator. Instruction Z on a hold is slightly quieter than `z_raw`. The bar's tracking-error test is the mapped residual, which does not beat `z_raw` on the closed loop.

**Delivery delay**, host decode time after the sample end, campaign means of the per-run medians. Alignment is the 0.1 ms clock match, in the sampler section.

| Kind | Delay p50, ms | Delay p95, ms | wide_after_first | Die max |
| --- | --- | --- | --- | --- |
| confirm | 158 | 229 | 0–8 | 68 |
| confirm-quiet | 155 | 226 | 0–5 | 71 |
| confirm-exit | 110 | 159 | 0–3 | 70 |
| confirm-accum | 153 | 218 | 0–3 | 68 |
| sweep | 158 | 225 | 0–2 | 71 |
| sweep-quiet | 161 | 229 | 0–3 | 71 |
| sweep-exit | 112 | 204 | 0–3 | 70 |
| ramp | 152 | 215 | 2–5 | 70 |
| peak-fma | 162 | 225 | 2 | 69 |
| mb82 | 150 | 216 | 0–2 | 61 |
| mb128 | 157 | 226 | 0 | 59 |
| mb30 | 82 | 121 | 0–4 | 58 |

Campaign delivery ratio minimum 0.99215 (an mb128 run). `overflow_decodes` maximum 0. Die maximum 71 °C. Loaded SM clocks seen: 2820, 2835, 2842, 2872, 2880, 2887 MHz. No 83 °C stop. `wide_after_first` is still not zero, so the ceiling bar stays unmet on the tracking interval too.

## Spin

Open-loop holds: 3–12 s at 82 SMs, 18–27 s at 56, 33–42 s at 30. Shed fraction is `(PM instructions − counted work × this run's own 82-SM instructions per op) / PM instructions`. At 82 SMs the fraction is 0 by that definition. Logged `active_sms` equals the commanded count on all three conditions.

**Default spin.** Cycles stay flat. `cyc30/cyc82` is 1.001–1.007. Shed at 56 SMs is 0.119–0.120. Shed at 30 SMs is 0.332–0.335. All five repeats, both plant groups. Pulse rate falls with the count (low group about 4.77×10^7, then 3.27×10^7, then 1.75×10^7) while instructions fall only part way (8.61×10^11, then 6.70×10^11, then 4.75×10^11). Cycles stay about 2.28–2.33×10^11 at every count. A full same-rate spin of the shed blocks would be a shed fraction of 1 − 30/82 = 0.63. The measured 0.33 means the spin loop issues fewer instructions than the FMA body. The instruction count is partly contaminated. On low-group r1 at 30 SMs the instruction ratio is 4.752/8.611 = 0.552 and the pulse ratio is 1.755/4.771 = 0.368.

**Quiet.** Cycles still flat (`cyc30/cyc82` 1.000–1.005). Shed is larger: about 0.166 at 56 SMs and 0.425–0.428 at 30. The 1 ms `%globaltimer` poll issues more than the default spin. It does not separate yielding from spinning.

**Exit.** Cycles fall with the command. `cyc30/cyc82` is 0.370–0.376. Thirty divided by 82 is 0.366. At 56 SMs, r1 cycles are 1.569×10^11 against 2.286×10^11 at 82, ratio 0.687, next to 56/82 = 0.683. Shed is about 0 to 0.001 at 82, 56, and 30, including −0.001 on one high-group 30-SM hold. Pulse rate, instructions, and cycles all follow the count. On r1 at 30 SMs, instructions 3.223×10^11 against 8.615×10^11 at 82, so instruction Z is 2.673 and the logged Z is 2.674. SM-busy follows useful occupancy when the shed blocks have returned. The ratios sit slightly above 30/82 and 56/82. The measured ratios are the result.

**Closed loop, early hold only** (3–14 s, scale 1, target 1.5), same comparison. Default confirm, low group: instructions about 6.63–6.65×10^11/s, cycles still about 2.28×10^11/s, instruction Z about 1.30, pulse Z about 1.48, about 55 SMs. r5 (49.389 million) is instructions 7.00×10^11, instruction Z 1.277, pulse Z 1.442, DRAM 0.066%. Quiet instructions are higher (about 6.96–7.36×10^11) and instruction Z is about 1.22. Exit instructions are lower (about 5.77–5.82×10^11 on the low group, 6.20×10^11 on the high group) and cycles fall to about 1.53–1.62×10^11. Early-hold instruction Z against pulse Z, exit: r1 1.483 / 1.482, r2 1.481 / 1.478, r3 1.493 / 1.493, r4 1.442 / 1.443, r5 1.445 / 1.441. Fifty-five divided by 82, times 2.285×10^11, is 1.534×10^11, next to the measured exit early cycles of 1.543×10^11 on r1.

`GPUTRONIC_IDLE_SLEEP` was not added. The tenth-pass continuation ruled out per-SM sleep as a control mechanism. Spin, quiet, and exit already separate on this sweep, so the optional sleep switch was not required to see the difference. Exit is a measurement condition here. It is not adopted as the controller.

## The exit stall on the closed loop

On every confirm-exit run the log shows exactly 57 `[SPAWN]` lines and then `[IDLE] spawns=57 relaunches=0`. The last spawn's `us=` is the rest of the 75 s:

| Run | Last spawn | Live windows end | STATS mean Z | STATS samples |
| --- | --- | --- | --- | --- |
| r1 | 59.04 s, count 57 | t = 15.97 s | 1.4938 | 272,908 |
| r2 | 58.60 s, count 57 | (same pattern) | 1.4934 | 291,564 |
| r3 | 65.25 s, count 57 | t = 9.75 s | 1.4927 | 153,510 |
| r4 | 56.23 s, count 57 | a few dozen load windows | 1.4809 | 307,621 |
| r5 | 56.42 s, count 57 | a few dozen load windows | 1.4798 | 294,816 |

Freeze time plus that spawn duration is the 75 s run. During the stall the once-per-second telemetry keeps the same Z, count, and rate, while `total_work_pulses` keeps climbing. On r1 at t = 70 s the pulse word is 2,277,251,792 and Z is 1.616 at 59 SMs. At t = 74 s the pulse word is 2,412,459,904 (about 3.39×10^7 pulses/s over those 4 s) and the telemetry is still Z 1.616, n = 59, rate 29,441,432. The loadfile thread keeps writing that frozen struct and keeps updating scale. The fast CSV for r1/confirm-exit is 34 MB against 129 MB for the spinning r1/confirm. STATS `mean_Z` near 1.49 is the live prefix, not a 60 s hold at 1.616. The process then prints `Stopped cleanly`.

PM after the freeze, duration-weighted, shows the GPU stayed at the stuck command. r1/confirm-exit: instructions 5.82×10^11/s over 3–14 s, 6.10×10^11 over 18–43 s, 6.13×10^11 over 50–72 s. The schedule's return to scale 1.0 does not appear. r3 froze before the load step, and the PM series has no step. r5 shows the same stuck-through-return pattern, at the high group's DRAM percent (about 0.045). The spinning r1/confirm, for contrast, moves instructions 6.64×10^11, then 7.11×10^11, then 6.78×10^11, and the cycles stay full.

The closed-loop exit path blocked the control thread inside one host relaunch for the rest of the run. The GPU kept completing pulses at the stuck command. This pass does not name a deeper mechanism and does not change the spawn path. Open-loop sweep-exit does not hunt, so it does not storm-relaunch, and those runs stayed live through 45 s. The exit tracking result to quote is the open-loop sweep, plus the closed-loop early hold. Judging exit as a controller belongs to the actuator-yield pass, which was not started.

## Memory-bound kernel

`tests/pm_membound.cu`, target `make pm-membound`. It does not link the law. Ground truth is completed passes times the buffer size, printed by the program. The sensor does not read that count.

Device L2 is 67,108,864 bytes. The buffers were 512 MiB and 128 MiB, both larger than L2. Five interleaved repeats of each: 28,000 passes of 512 MiB at 82 SMs, 28,000 passes of 512 MiB at 30 SMs, 56,000 passes of 128 MiB at 82 SMs. Threads 256. The first binning pass capped PM coverage at 32 s and cut the 30-SM kernel (43–45 s) short. The corrected bins cover about 58 s, and the body (DRAM above 10%, trim 300 ms) covers the kernel (body 43–46 s).

| Run | Bytes/s | stdout s | DRAM % | Z_mem (ref 81.364) | Z_inst (FMA peak) | Cycles/s |
| --- | --- | --- | --- | --- | --- | --- |
| mb82 r1 | 7.828e11 | 19.20 | 81.209 | 1.002 | 52.69 | 2.211e11 |
| mb82 r2 | 7.822e11 | 19.22 | 81.364 | 1.000 | 52.64 | 2.217e11 |
| mb82 r3 | 7.820e11 | 19.22 | 81.031 | 1.004 | 52.86 | 2.208e11 |
| mb82 r4 | 8.068e11 | 18.63 | 82.828 | 0.982 | 52.78 | 2.255e11 |
| mb82 r5 | 8.063e11 | 18.64 | 82.181 | 0.990 | 53.19 | 2.238e11 |
| mb30 r1–r5 | 3.368e11–3.485e11 | 43.13–44.64 | 35.4–37.0 | 2.20–2.30 | 113–120 | 8.12e10–8.48e10 |
| mb128 r1–r3 | 7.886e11–7.889e11 | 9.53 | 82.5–82.7 | 0.984–0.986 | 51.3–51.6 | 2.25e11 |
| mb128 r4–r5 | 8.125e11–8.137e11 | 9.24–9.25 | 86.6–86.7 | 0.938–0.940 | 50.4 | 2.36e11 |

`Z_mem` tracks the bytes. `Z_inst` reads about 50 while the 82-SM stream is at its bandwidth. That is the case one signal gets wrong. On mb30, cycles are about 30/82 of the 82-SM stream (8.2×10^10 against about 2.21×10^11), so cycles follow resident SMs on this kernel too. Instruction rate on the 82-SM stream is about 1.67–1.74×10^10/s.

## Combination considered, and not adopted

`min(Z_inst, Z_mem)` using the device-peak references, read as "the pipe closer to its own peak."

On the memory stream the minimum is `Z_mem`, about 0.98–1.00, and that is the right pipe. On the spinning confirm early hold the minimum is `Z_inst`, about 1.27–1.34, while pulse Z is 1.44–1.49. Shed issue makes the chip look closer to the instruction peak than the pulse rate is. On exit early, the minimum is `Z_inst` about 1.44–1.54, close to pulse Z, while `Z_mem` is about 65 (low group) or about 1100 (high group). The minimum gets the memory kernel right and the spinning compute kernel wrong by about 0.15 Z. No combination law is picked. The schema stays the two component Zs, raw and EMA, each under its calibrated reference and under its one device-peak reference, with SM-busy logged beside them.

## Item 8

`git branch -r --contains 02bf0cd` prints nothing. `git cat-file -t 02bf0cd` prints `commit`. No remote branch contains it. The old chain `5d08049` through `29e0547`, including `fb3405f`, is on no origin branch. `docs/directives/README.md` line 3 is the long index, and it says that. The sixteenth file on `main` and on `controller-fixes` matches the file in `02bf0cd`. No archive branch was created. Nothing was force-pushed.

## Checks

`make host-check` and `make sim-check` in `/tmp/gputronic-nineteenth`, this session, used `gcc` and did not invoke `nvcc`.

- `host-check PASS`.
- Primary load checksum `6af6e44df8ed4157` match. Load in band 38.5% (core 36–48 met). Moves 183 (core 467–621 missed, and the 30% band missed). Load Z SD 0.0373 against conf-a1 0.0372 (met).
- Compiled-clamp load checksum `8cc69e6b27bdccd8`.
- Z = 1 load checksum `a2a52dd0e442efd2`.
- The ramp checksums are not part of `sim-check` output. They were not reprinted.

`make pmsample` and `make pm-membound` are the new targets. Both binaries ran through the campaign above.

Unset Gold, `./build/gputronic_gold check` from this worktree, no test switch set, this session, GPU idle at 33 °C before the run. Dyno PASS, R² 0.9950. Closed-loop gate PASS. `[CHECK] z_mean=1.457`. `[STATS] samples=326276 mean_Z=1.4567 std_Z=0.0250 active_sms=49..57`. Launch 82, SMs 82 and 83 left out, floor 2, target 1.50 on the closed half, Kp 0.550, Ki 0.0800, Kd 0, deadband 0.080, tensor sensor off, integral clamp printed as 3.28 SMs. `rate_ref` 614,035 pulses/s is the unset self-test kernel, not the full-pipe plant. The shape matches an unset Gold check. The lab checkout's old report files were restored after this run; the stdout above is the record.

`git ls-files logs` is empty. `.gitignore` lists `logs/`. The new logs stay in `/media/dad/1TB HDD/GPUtronic-logs/2026-11-30_nineteenth-pass/`.

`main` and `controller-fixes` were not moved. Nothing was force-pushed. The module option was not used.

## Not started

The controller redesign (one decision per window, and the rest of that directive when it exists) was not started. The actuator-yield pass was not started. The sixteenth measurement was not started. The desktop was not changed. `libsmctrl` was not used. Clocks, power, and temperature stayed with the driver. Kp and Ki were not retuned. The eighteenth plant was not edited. The primary-load move count stays 183 against the 467–621 band, the ramp stays 775 moves against 2,226, the lag stays 48 ms, and the noise gain stays 1.0, as recorded in `docs/analysis/eighteenth-pass-2026-11-29.md`.

If a later directive forms Z from PM Sampling, the evidence here says to do it only with shed blocks actually off the SM, to treat instructions as counted work rather than as completions, to keep a separate memory Z, and to budget a decode delay of about 100–160 ms. That directive was not written and was not started.
