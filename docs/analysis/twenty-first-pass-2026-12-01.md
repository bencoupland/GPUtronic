# Twenty-first pass, 1 December 2026

Measured on the RTX 5080. The sweep finished at 00:25 on 2 December. The report keeps the pass date.

No window in this set both keeps the fixed-count scatter inside the 0.08 band and finishes half of a 1.2 load step inside one 16.7 ms frame. The scatter reaches the 0.08 band before the window is fast enough for a 16.7 ms frame. There is no recommended sample period from these five windows.

The shortest window that stays inside the band at a count of 82 is 8 ms, and half of its load step takes 23.0 ms. At the feedforward count, near 56 SMs, even 8 ms leaves 8 to 15 percent of samples outside ±0.08. The windows that do finish the step inside 16.7 ms (500 µs, 1 ms, 2 ms, 4 ms) have more samples outside the band, and the 136 ms wave is still in them from 1 ms upward.

## What was run

Open loop, count held, on the full-pipe plant. `PEAK_ACC=32`, `PEAK_ROUNDS=512`, `THREADS=512`, launch 82 of 84 SMs, floor 2, shed blocks spinning. Work scale, the 1 ms mapped pulse, and the 1 ms control cache stayed on. The pulse batch and the cache stayed at 1 ms because turning the mapped pulse off collapsed the rate in the fourteenth pass, and a 100 µs cache collapsed the rate during warmup. The window itself did close at the short setting: a request of 500 µs closed every 0.54 ms. The scatter at that setting is the measurement.

`GPUTRONIC_RATE_WIN_US` selected 500, 1000, 2000, 4000, and 8000 µs. Unset, the window stays 8 ms. The host printed `[RATE] window N us (unset keeps 8000)` on every run, including 500.

Two counts. One is 82, the launch count. The other is this run's feedforward count for target 1.5, rounded. The schedule is read before calibration, so it cannot name that count. `GPUTRONIC_HOLD_NFF=1` is a test switch, off by default. After calibration it holds the open-loop count at `n_ff` rounded to an integer. Most runs rounded to 56. The first hold rounded to 58 (`n_ff` 58.1, `rate_ref` 46.96 million). A few holds rounded to 55 or 57.

Holds lasted 15.0 s. The rate state restarts at the end of calibration, and the first few milliseconds sit at the Z ceiling, so scored samples start at 100 ms. The scored stretch is 14.90 s. Five repeats of each window and each count, 50 holds, interleaved. The trace asks for a 100 µs bin. The host wrote a sample about every 0.27 ms. `GPUTRONIC_NO_CSV=1` skipped the 10 µs control-thread file. The binned trace is the load log.

Then the same confirm schedule as the fourteenth pass, count held at the rounded feedforward value, five repeats at each window, 25 steps. The schedule is 1.0 for 15 s, 1.2 for 30 s, 1.0 for 30 s. The 1.2 scale changes the FMA rounds from 512 to 614, so the counted rate should rise by 614/512 = 1.199 if the count stays put. An optional load step at a held count of 82 was not run.

A 3 s dress rehearsal, `smoke-rate/`, is in the log store and is not one of the five repeats.

Every hold and every step returned rc 0. No run was dropped. No run reached 83 °C. The die peaked at 66 °C. The board peaked at 223 W against a 360 W limit. While the board was drawing at least 150 W, the SM clock was 2835–2887 MHz on 2675 of 2679 samples. Four launch samples, still at 53–55 °C, read 2700–2767 MHz on the way up. Memory clock on those loaded samples was 14801 MHz, one sample 15001 MHz. Power-violation and thermal-violation bits were 0 across 2904 dmon samples. Clock-event reasons at the snapshots were 0.

The card came back from the reboot on driver 595.112.07, kernel 7.0.0-44-generic, open kernel module and NVML at the same version. Earlier passes were on 595.99.02. The toolkit for the build is CUDA 12.8, `sm_120`. The start snapshot was PCIe 3.0 x16, display Enabled, idle at 43 °C and 34 W.

Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-01_twenty-first-pass/`. Each run has `stdout.txt`, `trace.csv`, `dmon.txt`, `gpu-start.csv`, and `gpu-end.csv`. The two figure files next to this note are the scored summary. The raw traces stay in the log store.

## How a sample is scored

Fixed before the runs, in the analyzer on this branch. A window is inside the 0.08 band only when every hold at that window, both counts and all five repeats, has at least 95 percent of its scored samples inside ±0.08 of that hold's median `z_raw`. The 0.08 figure is the deadband. It acts on samples, so the test is the samples.

Autocorrelation is on a 4 ms grid, last sample in each bin, lags 50–400 ms. A wave is present when the coefficient at that lag is at least 0.20 and is a local peak against the lags 8 ms either side.

The largest gap in the sorted `rate_ref` values, when that gap is over 0.5 million, is the cluster split. That rule separates one hold at 44.19 million from the other 74 runs. The historical 47 million and 49 million groups sit closer together than that outlier, so the same rule does not draw a line between them. Both groups are labelled in the tables (47 below 48.5 million, 49 at or above it, 44 for the one outlier) and the outlier stays in the 82-count, 4 ms row. It was already at 2835–2887 MHz and peaked at 213 W, so it is a loaded sample.

The fourteenth-pass half-change walks to the extreme `z_raw` inside the next 80 ms. At a short window that extreme is a spike: one 500 µs step reached `z_raw` 4.3, and the halfway point to that spike is 68.6 ms. That number is kept in the step table as the fourteenth counterpart. It is not the sensor delay.

The delay quoted for the frame is the settled half. The pre-step level is the median `z_raw` from 12 s to 15 s. The load level is the median from 20 s to 40 s, inside the 1.2 hold. Half the change is the first time a 4-sample trailing median, after 15 s, reaches the midpoint. This definition was added after the runs, because the extreme-in-80 ms reading is not a delay when the extreme is a spike. Both columns are in the table. At 8 ms the two medians agree (23.0 ms settled, 23.3 ms to the extreme), and the fourteenth pass at 8 ms with the law moving the count was 24.06 ms.

A window is fast enough for a 16.7 ms frame when the median settled half across its five rising steps is under 16.7 ms. All 25 steps reached a settled half.

## Scatter

Scored SD is the standard deviation of `z_raw` from 100 ms to the end of the hold. The median of the 500 ms block SDs matches it within a few thousandths, so the number is the hold and not one bad block. "Inside" is the fraction of scored samples within ±0.08 of the median. A row passes the band only at 0.95 or above, and a window passes only when every row at both counts does.

| window | count | median SD | median inside | range of inside | 136 ms wave | 48 ms wave |
|---:|---|---:|---:|---|---|---|
| 500 µs | ~56 | 0.290 | 0.165 | 0.13–0.20 | 0/5 | 0/5 |
| 500 µs | 82 | 0.186 | 0.327 | 0.27–0.34 | 2/5 | 0/5 |
| 1 ms | ~56 | 0.127 | 0.741 | 0.73–0.75 | 5/5 | 0/5 |
| 1 ms | 82 | 0.090 | 0.827 | 0.82–0.84 | 5/5 | 0/5 |
| 2 ms | ~56 | 0.086 | 0.831 | 0.60–0.85 | 5/5 | 0/5 |
| 2 ms | 82 | 0.062 | 0.873 | 0.86–0.88 | 5/5 | 0/5 |
| 4 ms | ~56 | 0.061 | 0.832 | 0.82–0.84 | 5/5 | 0/5 |
| 4 ms | 82 | 0.044 | 0.882 | 0.87–0.92 | 5/5 | 0/5 |
| 8 ms | ~56 | 0.040 | 0.892 | 0.845–0.917 | 5/5 | 0/5 |
| 8 ms | 82 | 0.029 | 0.980 | 0.972–0.985 | 5/5 | 0/5 |

The only rows inside the band are the five 8 ms holds at 82 SMs. The five 8 ms holds near 56 SMs are all outside it. One 2 ms feedforward hold, `hold-r0-w2000-nff`, is noisier than its repeats (SD 0.104, inside 0.60, strongest lag 132 ms). It is kept.

The 136 ms wave is the wave from 1 ms through 8 ms on the 47 million holds. The coefficient at 136 ms rises as the window lengthens, from about 0.45–0.59 at 1 ms to about 0.73–0.76 at 8 ms. The exception at 8 ms is `hold-r0-w8000-nff`, whose strongest lag is 64 ms and whose coefficient at 136 ms is 0.40. At 500 µs it is buried: the strongest lag is often 272 ms with a weak coefficient, and the 136 ms coefficient is about 0.08–0.21. The 48 ms wave is absent on all 50 holds. `ac48` is negative on the 47 million holds, except `hold-r0-w8000-nff` (`rate_ref` 46.34 million), whose strongest lag is 64 ms and whose `ac48` is +0.42.

Shortening the window did not take the 136 ms wave out of the series. It left the same wave, and it added shorter scatter that crosses ±0.08 more often.

If the test were "SD at most 0.08" rather than "95 percent of samples inside ±0.08", the 4 ms window at the feedforward count would be the shortest that also finishes the step inside the frame (SD 0.061, settled half 11.2 ms). The 2 ms window is just past that SD (0.086). That is a sensitivity. It is not the verdict. The deadband acts on samples, and at 8 ms near 56 SMs about 8 to 15 percent of samples are still outside ±0.08, with the 136 ms wave in them.

The measurement refuses a 1–2 ms period. The expected period was nearer 1–2 ms than 8 ms. The 500 µs window closed at 0.54 ms, and its feedforward SD is 0.29.

## Held-count delay

The post-step median divided by the pre-step median is 1.181 to 1.212 on all 25 steps. The round scale is 1.199. The count in the timed trace is a single value on every step. `active_sms` ranges printed by STATS include calibration and are wider than the hold.

| window | settled half, five repeats (ms) | median | windows of delay | first change, median (ms) | fast for 16.7 ms |
|---:|---|---:|---:|---:|---|
| 500 µs | 0.71, 1.10, 2.90, 3.15, 3.48 | 2.90 | 5.4 | 0.47 | yes |
| 1 ms | 1.31, 3.27, 4.02, 4.70, 4.86 | 4.02 | 3.7 | 0.77 | yes |
| 2 ms | 3.04, 7.04, 8.17, 8.50, 8.59 | 8.17 | 4.2 | 0.85 | yes |
| 4 ms | 8.53, 10.20, 11.21, 12.90, 15.02 | 11.21 | 2.8 | 1.76 | yes |
| 8 ms | 14.77, 22.67, 23.04, 23.83, 26.25 | 23.04 | 2.8 | 6.51 | no |

"Windows of delay" is the median settled half divided by the median gap between window closes (0.54, 1.08, 1.93, 4.07, 8.10 ms).

At 8 ms the fourteenth first-change rule, the next sample at least 5e-6 away from the pre-step Z, has median 6.51 ms, about one window. The fourteenth pass, with the law moving the count, reported 7.88 ms and 24.06 ms at 8 ms. The held-count sensor is in the same place. At 500 µs that same 5e-6 rule trips on the next sample, under 1 ms, which is the window closing and is not yet half the step. One repeat at 4 ms trips it at 0.09 ms the same way. The settled half is the delay.

The extreme-in-80 ms halves at 500 µs were 68.6, 4.8, 35.2, 3.2, and 4.1 ms. The median of those, 4.8 ms, hides the spikes. They are listed per run below and are not used for the frame.

## Two rate groups, and the display

Forty-nine holds and the load steps through `step-r3-w1000` calibrate at 46.3 to 47.6 million pulses/s, apart from the one 44.19 million hold. From `step-r3-w2000` through the last run, nine steps calibrate at 49.19 to 49.36 million. No hold landed in the 49 million group. The groups are labelled. Neither was dropped.

On the nine 49 million steps, the pre-step stretch (100 ms to 15 s, count held) does not prefer 136 ms. The coefficient there is about zero, except on the noisy 500 µs runs. The strongest lag is often 52 ms, with a coefficient from 0.07 to 0.35. One of those nine, `step-r4-w1000`, meets the local-peak rule at 48 ms (coefficient 0.23). That is a single repeat, not a clean 48 ms line across the group.

The display was Enabled at 23:34, at the start of the sweep, and at the start of `step-r3-w1000` (00:11:43). The end snapshot of that run (00:13:04) was Disabled, and the display stayed Disabled through the last run. This seat did not blank it. The counted rate inside the run that ended Disabled stayed level: the median rate before the load was 32.72 million pulses/s (`z_raw` 1.443), and the median on the return, from 50 s to 70 s, was 33.12 million (`z_raw` 1.425). The step from the 47 million calibration to the 49 million calibration falls between the end of `step-r3-w1000` and the next calibration, at the same time as the display report changed. No cause is named here. The sixteenth measurement stays deferred.

The gpu-end snapshots are after the process has exited. They read 32–69 W and are not the loaded power. Loaded power and temperature are the dmon peaks in the tables and the 223 W / 66 °C figures above.

## Every hold

Campaign order. Count is the single `active_sms` in the timed trace. Group is 44, 47, or 49 as above. SD and inside are the scored stretch. Lag is the strongest autocorrelation lag. The 136 ms column is the wave flag, which can be true when a neighbouring lag is slightly stronger. Every hold is 15.0 s. Loaded SM clock 2835–2887 MHz. Peak temperature is the dmon maximum.

| run | µs | count | rate_ref, millions | group | n_ff | SD | inside | lag ms | ac136 | 136 ms | peak °C |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| hold-r0-w0500-nff | 500 | 58 | 46.96 | 47 | 58.1 | 0.320 | 0.165 | 100 | 0.084 | no | 60 |
| hold-r0-w1000-82 | 1000 | 82 | 47.60 | 47 | 56.2 | 0.074 | 0.827 | 136 | 0.494 | yes | 63 |
| hold-r0-w2000-nff | 2000 | 56 | 46.97 | 47 | 55.8 | 0.104 | 0.596 | 132 | 0.299 | yes | 62 |
| hold-r0-w4000-82 | 4000 | 82 | 44.19 | 44 | 53.6 | 0.047 | 0.923 | 68 | 0.304 | yes | 63 |
| hold-r0-w8000-nff | 8000 | 55 | 46.34 | 47 | 54.7 | 0.058 | 0.845 | 64 | 0.405 | yes | 63 |
| hold-r0-w0500-82 | 500 | 82 | 47.35 | 47 | 55.7 | 0.189 | 0.327 | 136 | 0.184 | no | 64 |
| hold-r0-w1000-nff | 1000 | 56 | 47.26 | 47 | 55.9 | 0.127 | 0.741 | 136 | 0.515 | yes | 63 |
| hold-r0-w2000-82 | 2000 | 82 | 47.21 | 47 | 55.8 | 0.062 | 0.857 | 136 | 0.653 | yes | 65 |
| hold-r0-w4000-nff | 4000 | 56 | 47.25 | 47 | 56.2 | 0.062 | 0.827 | 136 | 0.681 | yes | 63 |
| hold-r0-w8000-82 | 8000 | 82 | 47.23 | 47 | 56.0 | 0.028 | 0.985 | 136 | 0.755 | yes | 65 |
| hold-r1-w1000-82 | 1000 | 82 | 46.58 | 47 | 55.0 | 0.091 | 0.837 | 136 | 0.520 | yes | 65 |
| hold-r1-w2000-nff | 2000 | 56 | 47.24 | 47 | 56.0 | 0.086 | 0.831 | 136 | 0.652 | yes | 64 |
| hold-r1-w4000-82 | 4000 | 82 | 47.35 | 47 | 56.4 | 0.042 | 0.887 | 136 | 0.726 | yes | 65 |
| hold-r1-w8000-nff | 8000 | 56 | 47.42 | 47 | 56.3 | 0.042 | 0.892 | 136 | 0.707 | yes | 64 |
| hold-r1-w0500-82 | 500 | 82 | 47.34 | 47 | 55.7 | 0.184 | 0.335 | 272 | 0.146 | no | 65 |
| hold-r1-w1000-nff | 1000 | 56 | 47.28 | 47 | 55.6 | 0.125 | 0.752 | 136 | 0.527 | yes | 64 |
| hold-r1-w2000-82 | 2000 | 82 | 47.31 | 47 | 55.6 | 0.062 | 0.872 | 136 | 0.626 | yes | 65 |
| hold-r1-w4000-nff | 4000 | 56 | 47.33 | 47 | 55.6 | 0.062 | 0.824 | 136 | 0.691 | yes | 64 |
| hold-r1-w8000-82 | 8000 | 82 | 47.32 | 47 | 55.9 | 0.029 | 0.984 | 136 | 0.757 | yes | 65 |
| hold-r1-w0500-nff | 500 | 56 | 47.29 | 47 | 55.8 | 0.282 | 0.195 | 136 | 0.178 | no | 64 |
| hold-r2-w2000-nff | 2000 | 56 | 47.20 | 47 | 55.5 | 0.088 | 0.828 | 136 | 0.618 | yes | 63 |
| hold-r2-w4000-82 | 4000 | 82 | 47.27 | 47 | 56.4 | 0.044 | 0.874 | 136 | 0.693 | yes | 65 |
| hold-r2-w8000-nff | 8000 | 55 | 47.18 | 47 | 55.5 | 0.040 | 0.892 | 136 | 0.742 | yes | 64 |
| hold-r2-w0500-82 | 500 | 82 | 47.05 | 47 | 55.6 | 0.184 | 0.342 | 136 | 0.214 | yes | 65 |
| hold-r2-w1000-nff | 1000 | 56 | 47.39 | 47 | 56.4 | 0.138 | 0.732 | 136 | 0.449 | yes | 64 |
| hold-r2-w2000-82 | 2000 | 82 | 47.39 | 47 | 55.8 | 0.061 | 0.879 | 136 | 0.692 | yes | 65 |
| hold-r2-w4000-nff | 4000 | 56 | 47.38 | 47 | 55.8 | 0.061 | 0.832 | 136 | 0.727 | yes | 64 |
| hold-r2-w8000-82 | 8000 | 82 | 47.43 | 47 | 55.6 | 0.029 | 0.980 | 136 | 0.727 | yes | 65 |
| hold-r2-w0500-nff | 500 | 56 | 47.41 | 47 | 56.0 | 0.300 | 0.132 | 272 | 0.135 | no | 64 |
| hold-r2-w1000-82 | 1000 | 82 | 47.41 | 47 | 55.8 | 0.091 | 0.822 | 136 | 0.542 | yes | 65 |
| hold-r3-w4000-82 | 4000 | 82 | 47.27 | 47 | 56.3 | 0.045 | 0.871 | 136 | 0.737 | yes | 66 |
| hold-r3-w8000-nff | 8000 | 56 | 47.44 | 47 | 56.0 | 0.040 | 0.898 | 136 | 0.731 | yes | 65 |
| hold-r3-w0500-82 | 500 | 82 | 47.16 | 47 | 56.2 | 0.194 | 0.267 | 272 | 0.104 | no | 65 |
| hold-r3-w1000-nff | 1000 | 56 | 47.42 | 47 | 56.2 | 0.127 | 0.735 | 136 | 0.530 | yes | 64 |
| hold-r3-w2000-82 | 2000 | 82 | 47.22 | 47 | 56.1 | 0.063 | 0.873 | 136 | 0.697 | yes | 66 |
| hold-r3-w4000-nff | 4000 | 56 | 47.43 | 47 | 56.3 | 0.060 | 0.841 | 136 | 0.716 | yes | 64 |
| hold-r3-w8000-82 | 8000 | 82 | 47.39 | 47 | 56.2 | 0.029 | 0.972 | 136 | 0.757 | yes | 66 |
| hold-r3-w0500-nff | 500 | 56 | 47.38 | 47 | 55.8 | 0.290 | 0.156 | 136 | 0.143 | no | 65 |
| hold-r3-w1000-82 | 1000 | 82 | 47.36 | 47 | 55.8 | 0.090 | 0.827 | 136 | 0.587 | yes | 66 |
| hold-r3-w2000-nff | 2000 | 56 | 47.31 | 47 | 56.4 | 0.085 | 0.843 | 136 | 0.680 | yes | 65 |
| hold-r4-w8000-nff | 8000 | 56 | 47.44 | 47 | 56.0 | 0.038 | 0.917 | 136 | 0.743 | yes | 65 |
| hold-r4-w0500-82 | 500 | 82 | 47.40 | 47 | 55.9 | 0.186 | 0.303 | 272 | 0.204 | yes | 66 |
| hold-r4-w1000-nff | 1000 | 56 | 47.46 | 47 | 56.0 | 0.138 | 0.748 | 136 | 0.475 | yes | 66 |
| hold-r4-w2000-82 | 2000 | 82 | 47.40 | 47 | 55.6 | 0.061 | 0.877 | 136 | 0.656 | yes | 66 |
| hold-r4-w4000-nff | 4000 | 56 | 47.33 | 47 | 56.3 | 0.059 | 0.844 | 136 | 0.732 | yes | 64 |
| hold-r4-w8000-82 | 8000 | 82 | 47.42 | 47 | 56.2 | 0.029 | 0.978 | 136 | 0.755 | yes | 66 |
| hold-r4-w0500-nff | 500 | 56 | 47.26 | 47 | 55.7 | 0.280 | 0.172 | 132 | 0.137 | no | 65 |
| hold-r4-w1000-82 | 1000 | 82 | 47.48 | 47 | 56.0 | 0.086 | 0.832 | 136 | 0.537 | yes | 66 |
| hold-r4-w2000-nff | 2000 | 56 | 47.38 | 47 | 56.1 | 0.085 | 0.851 | 136 | 0.675 | yes | 64 |
| hold-r4-w4000-82 | 4000 | 82 | 47.39 | 47 | 56.4 | 0.044 | 0.882 | 136 | 0.735 | yes | 66 |

## Every load step

Count held for the whole timed section. First change is the fourteenth 5e-6 rule. Extreme half is halfway to the maximum `z_raw` in the next 80 ms. Settled half is halfway between the 12–15 s median and the 20–40 s median. Pre and post are those medians. Loaded SM clock 2835–2887 MHz, except four launch samples at 2700–2767 MHz on `step-r3-w1000`, `step-r3-w4000`, `step-r4-w0500`, and `step-r4-w8000`.

| run | µs | count | rate_ref, millions | group | n_ff | first ms | extreme half ms | settled half ms | settled, windows | pre | post | peak °C |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| step-r0-w0500 | 500 | 56 | 47.46 | 47 | 56.4 | 0.14 | 68.61 | 3.15 | 5.8 | 1.446 | 1.749 | 66 |
| step-r0-w1000 | 1000 | 56 | 47.30 | 47 | 56.0 | 0.84 | 18.28 | 3.27 | 3.0 | 1.443 | 1.721 | 65 |
| step-r0-w2000 | 2000 | 56 | 47.47 | 47 | 56.0 | 0.18 | 32.61 | 8.50 | 4.4 | 1.440 | 1.726 | 65 |
| step-r0-w4000 | 4000 | 56 | 47.31 | 47 | 56.2 | 2.58 | 63.05 | 15.02 | 3.7 | 1.440 | 1.730 | 65 |
| step-r0-w8000 | 8000 | 56 | 47.36 | 47 | 56.0 | 1.82 | 33.82 | 26.25 | 3.2 | 1.449 | 1.744 | 65 |
| step-r1-w2000 | 2000 | 56 | 47.25 | 47 | 56.0 | 2.13 | 10.24 | 8.59 | 4.5 | 1.436 | 1.726 | 65 |
| step-r1-w4000 | 4000 | 56 | 47.25 | 47 | 56.1 | 0.09 | 8.26 | 8.53 | 2.1 | 1.436 | 1.728 | 65 |
| step-r1-w8000 | 8000 | 56 | 47.25 | 47 | 56.1 | 6.61 | 14.50 | 14.77 | 1.9 | 1.443 | 1.737 | 65 |
| step-r1-w0500 | 500 | 56 | 47.22 | 47 | 56.2 | 0.47 | 4.79 | 2.90 | 5.4 | 1.440 | 1.746 | 66 |
| step-r1-w1000 | 1000 | 56 | 47.32 | 47 | 55.6 | 0.77 | 75.05 | 4.02 | 3.7 | 1.442 | 1.723 | 65 |
| step-r2-w8000 | 8000 | 56 | 47.35 | 47 | 55.7 | 6.51 | 30.69 | 23.04 | 2.8 | 1.448 | 1.744 | 64 |
| step-r2-w0500 | 500 | 56 | 47.35 | 47 | 56.0 | 0.44 | 35.22 | 0.71 | 1.3 | 1.442 | 1.745 | 66 |
| step-r2-w1000 | 1000 | 55 | 46.60 | 47 | 55.3 | 0.21 | 5.13 | 4.86 | 4.5 | 1.450 | 1.733 | 65 |
| step-r2-w2000 | 2000 | 56 | 47.18 | 47 | 56.1 | 0.85 | 2.77 | 3.04 | 1.6 | 1.433 | 1.723 | 65 |
| step-r2-w4000 | 4000 | 56 | 47.37 | 47 | 55.7 | 1.76 | 13.72 | 10.20 | 2.5 | 1.440 | 1.734 | 65 |
| step-r3-w1000 | 1000 | 56 | 47.20 | 47 | 55.8 | 0.78 | 7.03 | 1.31 | 1.2 | 1.443 | 1.724 | 66 |
| step-r3-w2000 | 2000 | 56 | 49.33 | 49 | 56.2 | 0.77 | 6.80 | 7.04 | 3.6 | 1.463 | 1.752 | 66 |
| step-r3-w4000 | 4000 | 56 | 49.31 | 49 | 56.0 | 0.38 | 12.35 | 12.90 | 3.2 | 1.460 | 1.751 | 66 |
| step-r3-w8000 | 8000 | 56 | 49.32 | 49 | 56.0 | 7.29 | 23.29 | 23.83 | 2.9 | 1.461 | 1.754 | 66 |
| step-r3-w0500 | 500 | 57 | 49.36 | 49 | 56.5 | 0.49 | 3.21 | 3.48 | 6.4 | 1.429 | 1.695 | 66 |
| step-r4-w4000 | 4000 | 56 | 49.34 | 49 | 56.3 | 2.55 | 10.67 | 11.21 | 2.8 | 1.460 | 1.749 | 65 |
| step-r4-w8000 | 8000 | 56 | 49.19 | 49 | 55.9 | 6.12 | 22.40 | 22.67 | 2.8 | 1.456 | 1.747 | 66 |
| step-r4-w0500 | 500 | 56 | 49.33 | 49 | 56.1 | 0.55 | 4.06 | 1.10 | 2.0 | 1.455 | 1.719 | 66 |
| step-r4-w1000 | 1000 | 56 | 49.33 | 49 | 56.2 | 0.34 | 4.43 | 4.70 | 4.4 | 1.467 | 1.758 | 66 |
| step-r4-w2000 | 2000 | 57 | 49.35 | 49 | 56.6 | 1.91 | 32.33 | 8.17 | 4.2 | 1.437 | 1.721 | 66 |

## Baseline and what stayed put

Before the sweep, on this tree:

- `make host-check` printed `host-check PASS`.
- `make sim-check` printed checksums `6af6e44df8ed4157`, `8cc69e6b27bdccd8`, and `a2a52dd0e442efd2`, and `sim-check complete`. Those are the eighteenth-pass bars. The simulator scored nothing in this pass.
- `git diff 8776556 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty.
- Kp 0.55, Ki 0.08, Kd 0, deadband 0.08. The host printed `[CTRL] target Z=1.50 Kp=0.550 Ki=0.0800 deadband=0.080`. The compiled default target on `8776556` is 1.0. This pass commanded 1.5 with `GPUTRONIC_TARGET_Z`.
- No `GPUTRONIC_LAW` selector.

`gold.cu` on this branch gained the hold-at-rounded-`n_ff` test switch, and the binned trace is written even when the 10 µs file is skipped. Both are off the law. The analyzer gained the scored-stretch rule before the runs, and the settled-half columns after them.

## Item 5

- **Branch and rule.** Yes. `test-results/2026-12-01_twenty-first-pass` from `8776556`, plus the directive docs. Nothing on `main`. No force-push. `test-results/2026-12-01_twentieth-pass` was not created.
- **Baseline intact.** Yes. `host-check` passed. The three eighteenth-pass checksums printed. The law, the gains, and the simulator plant match `8776556`. `GPUTRONIC_RATE_WIN_US=500` was accepted and printed.
- **No new law.** Yes. No `GPUTRONIC_LAW` selector. `src/gputronic_law.c` is unchanged.
- **Sweep complete.** Yes. Five windows, both counts, five holds each, 50 holds. Five held-count load steps at each window, 25 steps. None dropped. Each run is labelled by `rate_ref` and by the 44 / 47 / 49 group. The 82-count load step was not run, and is labelled here.
- **Figures reported.** Yes. Scored `z_raw` SD, the 500 ms block SD in the summary CSV, autocorrelation lag and the 136 ms and 48 ms flags, and first-change, extreme half, and settled half.
- **A verdict on the period.** Yes. The item-4 statement, with the tables above. No period is named.
- **The withdrawn bars were not reinstated.** Yes. No in-band bar and no move-count bar were applied. The compiled-clamp bars stayed withdrawn. The simulator was not the scoring ground.
- **Exclusions held.** Yes. No yield or idle-exit change, no sixteenth hunt, no display blanking from this seat, no PM sampling, no root counters, nothing merged to `main`. The display report changed on its own during `step-r3-w1000`. That is recorded above and was not a step this pass took.

## What this pass does not start

The later law, at a measured period, is not started. This pass did not produce a single period to build it at. The 2026-11-28 unlock is unspent. Actuator yield stays its own pass. The nineteenth-pass idle-exit stall is untouched. The driver, CUPTI, and a hardware request stay where the directive left them. The shader clock is not a target of this result.
