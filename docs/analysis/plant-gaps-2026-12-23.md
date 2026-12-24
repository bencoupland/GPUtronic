# Plant change in either direction, 2026-12-23

Branch `test-results/2026-12-23_plant-gaps`, started from `aee62aa`. Worktree `/tmp/gputronic-plant-gaps`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-23_plant-gaps/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 43 °C to 56 °C. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, and `total_work_pulses` were not changed. This branch is not merged to `main`.

The thirty-first pass first landed the refreshed docs on `main`. That landing is `2edf57f75f4ee780c25bca20352602f73cb74f3b`, parent `2dc4c6f`. It carries `README.md`, `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` from `controller-fixes` at `3c5edbe`. `make host-check` on that tree printed `host-check PASS`. `main` was pushed without force. `aee62aa` was not merged. The default-branch README now opens "Closed-loop deterministic control for parallel processors."

The same pass then asked for a sustained rate change in either direction to be detected and handled, so the loop returns toward Z = 1.5. The two cases are a slowdown that stays above one quarter of `rate_ref`, and a speed-up after a recalibration. The test bodies are the ones from the thirtieth pass: `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US`, and `GPUTRONIC_UNIT_HOLD_CLEAR_AFTER_S`.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test, or that a threshold was chosen from the previous logs.

## What changed

The collapse rule is unchanged. After admission, if pulses are still arriving, the command is already the launch, silence is not holding, and `rate_ema` stays below one quarter of `rate_ref` for 0.25 s, the controller still prints `[PLANT]` and measures again.

That rule misses both gaps. A 600 µs hold slows the plant, but the rate stays above one quarter of `rate_ref`, and the count sits short of the launch. A speed-up raises the rate and lowers the count, so the collapse rule does not look at it.

A second rule now covers either direction. For the first 4 s after admission it waits, because the count is still leaving the launch. After that, if pulses are still arriving, silence is not holding, and Z stays more than 0.40 away from the request for 1.0 s, the controller prints `[PLANT]` with `reason=z` and runs the same remeasurement and the same admission rule. The collapse print now also carries Z and `reason=collapse`.

Those three numbers were chosen from the 21 December logs, before this run. On the Transfer and Episode checks, Z stayed outside 0.40 for about 1.3 s while the count came down from the launch, and that settle ended about 2.8 s after the closed loop started. After a 4 s grace, those same checks, the rebuilt Gold check, and the successful 2000 µs re-close stayed inside 0.40, apart from spikes of a few milliseconds. The 600 µs hold stayed near Z 2.5, and the speed-up stayed near Z 0.32. Both are outside 0.40 by a wide margin. The 0.08 deadband was not used as the trigger: the 2000 µs re-close already spent part of its window outside that band while mean Z sat next to 1.5.

`make host-check` on this branch printed `host-check PASS`. The CPU test now covers a Z inside the band, a miss during the settle, a miss shorter than 1.0 s, a sustained miss on the slow side, a sustained miss on the fast side, and silence.

The function frame and the copy at the end of `README.md` on this branch describe both rules. The gains were not changed.

## Gates on this binary

These are hardware runs. The checks command Z = 1.5. Mean Z is the CHECK window.

| Check | Result | Mean Z | Closed rate | Empty windows |
|---|---|---|---|---|
| Gold | PASS | 1.451 | 383,061 pulses/s | dyno 0 of 1657; closed 0 of 2564 |
| Transfer | PASS | 1.477 | 166,021 pulses/s, 5.440 GFLOP/s | dyno 0 of 3487; closed 0 of 3261 |
| Episode | PASS | 1.424 | 474,354 pulses/s, 15.544 GFLOP/s | dyno 0 of 3487; closed 0 of 3260 |

Gold free-run was 549,001 pulses/s. Transfer free-run was 241,923 pulses/s, 7.927 GFLOP/s. Episode free-run was 683,089 pulses/s, 22.384 GFLOP/s. All three admitted the table. All three finished with `plant=0`. Gold side count and mapped pulses agreed, gap 0.

Gold CHECK mean Z is 0.049 under the 1.5 target. Transfer is 0.023 under. Episode is 0.076 under. Episode's mean is further under 1.5 than the 1.480 measured on the landed binary on 21 December. The gate still passed. No gain was changed from these means.

The Episode closed loop printed the 2 ms hold and cleared it. It did not release to the launch. Empty windows stayed 0. The new Z rule did not recalibrate any of the three checks.

## A slowdown that stays above one quarter of `rate_ref`

One 25 s run set `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US=600` and left the hold on. The first `rate_ref` was 533,972.4 pulses/s, so one quarter was 133,493.1. `[PLANT]` printed with `reason=z`, `rate_ema` 225,034.8, and Z 2.373. The rate was above one quarter of `rate_ref`. The count at that moment was not the launch: the 1 s samples before the print sat at 73 to 77 SMs.

The second `rate_ref` was 258,632.6 pulses/s. The half-launch rate was 102,026.5, and the scatter was 20,667.7. The drop, 156,606.1, was larger than the scatter. Admission printed `admit=1`. The new table set `n_ff` 62.5 and `sms_per_u` 39.0.

The score is the CSV from 4 s after the closed loop restarted on the new `rate_ref`, through the end of the run. Mean Z was 1.5012. 81.6 percent of samples were inside the 0.08 band. The mean count was 62.7 SMs. Z ranged from 1.400 to 1.906. The longest stretch more than 0.40 away from 1.5 was 7 ms, so the Z rule did not fire a second time. `plant=1`. Empty windows 0. Side gap 0.

The whole-run STATS mean Z was 1.7107. That figure includes the slowdown and the recalibration, so it is not the re-close score.

On 21 December the same 600 µs hold did not recalibrate, and last-10 s mean Z stayed at 2.479. This run recalibrated and re-closed next to 1.5.

## The plant speeds back up

Two 40 s runs set a 2000 µs hold after admission, then cleared that hold 16 s after it was armed. The collapse rule still caught the slowdown. The Z rule caught the speed-up.

| Run | First `rate_ref` | Slow `rate_ref` | Slow re-close, mean Z | After the clear | Third `rate_ref` | After the speed-up, mean Z |
|---|---|---|---|---|---|---|
| a | 534,207.6 | 79,087.6 | 1.4739, 83.2% in band, 57.9 SMs | Z 0.310, `reason=z` | 556,121.9 | 1.4465, 56.3% in band, 52.2 SMs |
| b | 559,693.7 | 79,624.2 | 1.4718, 82.2% in band, 58.1 SMs | Z 0.300, `reason=z` | 593,022.4 | 1.4718, 80.3% in band, 54.3 SMs |

The slow re-close is the CSV from 4 s after the closed loop started on the slow `rate_ref`, until 0.2 s before the rate jumped. The score after the speed-up is the CSV from 4 s after the closed loop started on the third `rate_ref`, through the end.

On both runs the slow table admitted. Run a: half rate 37,155.2, scatter 6,651.7, drop 41,932.4. Run b: half rate 37,221.2, scatter 5,585.9, drop 42,403.0. After the clear, `[PLANT]` printed with `reason=z`. Run a recalibrated at `rate_ema` 255,057.7 against the slow `rate_ref` 79,087.6. Run b recalibrated at `rate_ema` 265,141.4 against 79,624.2. The third table admitted on both runs. Run a: half rate 285,436.0, scatter 43,721.8, drop 270,685.9. Run b: half rate 305,189.5, scatter 43,468.6, drop 287,832.9. The third `rate_ref` returned near the first one.

Run a, after the speed-up, held mean Z 0.054 under 1.5, and 56.3 percent of samples were inside the 0.08 band. That mean is next to this session's Gold CHECK mean of 1.451. The band fraction is lower than run b. Z ranged from 1.344 to 1.666, and no sample stayed more than 0.40 away from 1.5. Run b held mean Z 0.028 under 1.5, with 80.3 percent in band. One sample reached 1.920; the stretch more than 0.40 away from 1.5 lasted 7 ms.

Both runs finished with `plant=2`, empty windows 0, and side gap 0. The whole-run STATS means, 1.4618 and 1.4814, include the collapse, the speed-up, and both recalibrations. They are not the re-close scores.

On 21 December the same speed-up left `rate_ref` at the slow value, Z near 0.32, and the count near 38 SMs. These two runs measured the plant again and returned the closed loop toward Z = 1.5.

## What this does not show

The hold is a test body. It is not a workload that chose a longer unit of its own. The speed-up is that same body returning to the normal unit length.

The Z rule waits 4 s after each admission. A plant change that starts and ends inside that settle is not this measurement. The collapse rule still runs during those 4 s, and it still needs the launch and a rate below one quarter of `rate_ref`.

The 1200 µs boundary from the thirtieth pass was not repeated.

No result here is a reason to merge this branch to `main`.
