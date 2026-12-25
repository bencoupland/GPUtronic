# Full-pipe load on the landed controller, 2026-12-24

Branch `test-results/2026-12-24_sm-saturation`, started from `main` at `53cc503`. Worktree `/tmp/gputronic-sm-sat`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-24_sm-saturation/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 30 °C to 62 °C. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, `total_work_pulses`, the silence rule, and both plant-change rules were not changed. This branch is not merged to `main`.

The thirty-fifth pass first landed `test-results/2026-12-24_check-window` (`5ab496a`) on `main`. That landing is `53cc5031b009994f916ac5ac9ded157eef5210fc`. Its parents are `42ef00d` and `5ab496a`. The merged tree is `7e152d8`, the same tree as the trial merge. The README still opens "Closed-loop deterministic control for parallel processors." `make host-check` on the merged tree printed `host-check PASS`, and that line is in the merge commit. `main` was pushed without force. `controller-fixes` was not merged.

The same pass then asked whether the landed controller holds Z when the RTX 5080 SMs are genuinely loaded, over windows longer than the 20 s checks.

The default Gold, Transfer, and Episode checks are light. On this session they drew about 65 W, and Transfer and Episode free-ran at 8.45 GFLOP/s and 21.90 GFLOP/s. A new kernel was not written for the heavy measurement. The existing full-pipe body already loads the SMs: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, with `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. One pulse on that body is 1,048,576 counted FLOPs. Those switches stay off unless a run sets them. The compiled clamp stayed in force. The fifteenth-pass clamp of 15 SMs was not used.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## Landed checks

These are hardware runs of the landed binary, made before the heavy plant. The checks command Z = 1.5. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span.

| Check | Result | CHECK mean | Continuous mean | Continuous ticks | Closed rate | Empty windows |
|---|---|---|---|---|---|---|
| Gold | PASS | 1.413 | 1.403 | 289,940 | 384,433 pulses/s | dyno 0 of 1657; closed 0 of 2565 |
| Transfer | PASS | 1.447 | 1.454 | 306,055 | 187,042 pulses/s, 6.129 GFLOP/s | dyno 0 of 3485; closed 0 of 3261 |
| Episode | PASS | 1.474 | 1.459 | 506,004 | 458,428 pulses/s, 15.022 GFLOP/s | dyno 0 of 3487; closed 0 of 3264 |

Gold free-run was 544,437 pulses/s. Transfer free-run was 257,983 pulses/s, 8.454 GFLOP/s. Episode free-run was 668,285 pulses/s, 21.898 GFLOP/s. All three admitted the table. All three finished with `plant=0`. Gold dyno R² was 0.9919. The side count matched the mapped pulses on Gold, `gap=0`.

Gold's continuous hold on that 18 s check sat at 1.403, with 40.6% of ticks inside the 0.08 band. The count drifted from 55 to 51. The integral ended at 1.263, and `integral_on_rail` was 26,632 of 306,477 PI ticks. The gate still passed, because that gate asks for a closed rate under 90% of free-run and a CHECK mean within 0.25 of 1.5. No gain was changed from this mean.

A later 60 s closed loop on the same light Gold plant, same session, held closer to the request. From 8 s through 60 s the continuous mean was 1.4564 over 881,091 ticks, with 70.5% of ticks inside the 0.08 band. The last 30 s continuous mean was 1.4592. `rate_ref` on that run was 598,357 pulses/s. The count sat between 52 and 57, mean 54.00. STATS mean Z was 1.4554. `plant=0`, empty windows 0, `integral_on_rail=0`. The 20 s Gold check and the 60 s light hold are not the same hold. The longer window is the one that sat near 1.46.

## Full-pipe admission and the open-loop plant

Every full-pipe launch admitted. `rate_ref` stayed in the 46.57–46.74 million pulses/s group. The 49 million group from 18 October did not appear.

| Run | `rate_ref` | Table n=61 / 41 / 20 / 2 | admit | n_ff at Z=1.5 |
|---|---|---|---|---|
| fullwidth 20 s | 46,575,180 | 34.47M / 23.85M / 11.48M / 1.14M | 1 | 82.0, target 1.0 |
| noise 82 SMs, 20 s | 46,714,140 | 35.39M / 23.93M / 11.32M / 1.14M | 1 | 82.0, target 1.0 |
| noise 56 SMs, 20 s | 46,572,456 | 34.70M / 23.81M / 11.71M / 1.14M | 1 | 82.0, target 1.0 |
| closed 90 s, a | 46,737,896 | 35.55M / 22.33M / 11.65M / 1.16M | 1 | 56.2 |
| closed 90 s, b | 46,706,752 | 35.37M / 23.40M / 11.35M / 1.15M | 1 | 55.7 |

The table has a slope. At 41 SMs the rate is about half the full-launch rate. Scatter on the closed-loop calibrations was 4.24–4.48 million pulses/s, smaller than the drop from the full rate to the 41-SM rate.

Open loop, from 8 s through 20 s of the 10 ms trace:

| Hold | Count | Mean Z | Rate | Counted TFLOP/s |
|---|---|---|---|---|
| fullwidth | 82 | 1.0007 | 46,653,023 pulses/s | 48.92 |
| noise 82 | 82 | 1.0035 | 46,644,728 pulses/s | 48.91 |
| noise 56 | 56 | 1.4545 | 32,079,591 pulses/s | 33.64 |

At 82 SMs the busy board drew about 209–210 W, the die sat near 59–60 °C, and the SM clock sat between 2,835 and 2,887 MHz. At 56 SMs the busy board drew about 185 W. The light checks, on the same card in the same session, drew about 65 W. The full-pipe body is the loaded plant.

## Closed loop on the full-pipe plant

Two 90 s closed loops commanded Z = 1.5. Calibration takes the first seconds, so the scored windows start at 8 s. `z_cont` here is the mean of `z_hat` on every control tick in that span, read from the CSV. `run` does not print `z_cont`.

| Run | Window | Continuous mean | Ticks | In 0.08 band | Count | Rate | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|---|
| a | 8–90 s | 1.4656 | 1,353,577 | 67.0% | 55.80 (54–60) | 31,953,218 pulses/s | 33.51 | 2,258 |
| a | last 60 s | 1.4665 | 994,559 | 67.5% | 55.78 (54–60) | 31,934,257 pulses/s | 33.49 | 1,753 |
| b | 8–90 s | 1.4745 | 1,683,577 | 76.7% | 55.43 (54–59) | 31,741,352 pulses/s | 33.28 | 2,691 |
| b | last 60 s | 1.4735 | 1,295,114 | 76.1% | 55.47 (54–59) | 31,763,016 pulses/s | 33.31 | 2,078 |

STATS mean Z, which includes the settle, was 1.4654 on run a and 1.4747 on run b. The 1 Hz samples over 8–90 s averaged 1.4655 and 1.4749. The continuous hold sits a little under 1.5, the same remainder the light checks have shown. Open loop at 56 SMs sat at 1.4545, and the closed loop sat on 54–58 SMs. The command is in the neighbourhood the open-loop plant names for Z = 1.5.

The count did not sit still. Run a used 54 through 60. Run b used 54 through 59. Most ticks were at 55 on run a and at 54 on run b. The 1 s prints show Z stepping between about 1.40 and 1.65 while the count steps by a few SMs. That is a moving hold around the request, not a stuck count and not a collapse.

On both 90 s runs the busy board drew about 185 W, the die sat at 56–61 °C, and the SM clock sat between 2,835 and 2,887 MHz. No sample raised a power or thermal slowdown reason. The clock did not fall through the hold. The longest control-tick gap was 8,863 µs on run a and 7,040 µs on run b.

## Silence and plant change

`[PLANT]` did not print on any run in this session. Every run finished with `plant=0`. Empty 8 ms windows were 0.

The light checks and the 60 s light hold printed no `[SILENCE]` line. Each full-pipe 90 s run printed five hold-and-resume pairs. Each pair entered at a 2 ms gap, kept the count at 54 or 55, and left on the next pulse. None of them released to 82. The longest pulse gap on those runs was 9.1 ms and 7.5 ms, short of the 40 ms release. The hold did what it is written to do: a short gap froze the count, and the next pulse returned to the PI.

The Z rule did not fire. Continuous Z stayed inside 0.40 of 1.5 after the settle. The collapse rule did not fire. The closed rate stayed near 32 million pulses/s, far above one quarter of `rate_ref`.

## What this says

The landed controller admits the full-pipe plant and holds Z near 1.47 for more than a minute while that plant is drawing about 185 W. The mean is close to the open-loop 56-SM hold. The remainder under 1.5 is the same size as on the light checks. Nothing in this measurement asks to move Kp or Ki.

The hold is not still. The count moved thousands of times in 90 s, and only about two thirds to three quarters of the ticks sat inside the 0.08 band. The 13 October full-pipe closed loop, on an earlier law, sat at 54 or 55 SMs with every one-second sample inside the band. This session's landed law keeps the mean, and it keeps moving the count.

The 20 s Gold check on this session sat at continuous Z 1.403. The 60 s light hold on the same plant sat at 1.456. A low 20 s check is not, by itself, the longer hold.

## What this does not show

This pass does not change the law, the gains, or the gate. It does not remeasure the plant-change cases. It does not run the 49 million plant, because that group did not appear. It does not blank the display. The results branch stays off `main`.
