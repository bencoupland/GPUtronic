# Milder plant change after admission, 2026-12-21

Branch `test-results/2026-12-21_plant-readmit`, started from `2dc4c6f`. Worktree `/tmp/gputronic-plant-readmit`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-21_plant-readmit/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 36 °C to 58 °C. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, and `total_work_pulses` were not changed. This branch is not merged to `main`.

The thirtieth pass approved one landing of `0af67d8` onto `main`, then asked for a milder slowdown after admission: enough to print `[PLANT]`, with a fresh table whose slope is still larger than its scatter. The landing is merge `2dc4c6f61f5009efa226848cfc2bffa876a2e588`, parents `86ee4c1` and `0af67d8`. `make host-check` on that merged tree printed `host-check PASS`. `main` was pushed without force. The docs on `controller-fixes` were left there. The README refresh on that branch still describes `main` as `86ee4c1`, so landing it would have put a stale note on `main`.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## What changed

The landed binary already had the after-calibration hold, `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US`. The sweep below used that binary. Calibration saw the normal Gold plant and admitted it. Then each unit was stretched by the hold.

One test switch was added after that sweep, for the speed-up observation. `GPUTRONIC_UNIT_HOLD_CLEAR_AFTER_S` writes the hold back to 0 after the after-calibration hold has been on for that many seconds. Unset, the symbol stays as the hold left it. The law, the gains, admission, the side count, and `total_work_pulses` were not changed. The switch is off unless both environment variables are set.

`make host-check` on the tree with that switch printed `host-check PASS`. A Gold check on the rebuilt binary also passed, CHECK mean Z 1.493, free-run 563,760 pulses/s, closed 377,304 pulses/s, empty windows 0, side gap 0. That check is a default-path confirmation. The three checks in the next section are the landed binary.

## Gates on the landed binary

These are hardware runs. The checks command Z = 1.5. Mean Z is the CHECK window.

| Check | Result | Mean Z | Closed rate | Empty windows |
|---|---|---|---|---|
| Gold | PASS | 1.429 | 361,217 pulses/s | dyno 0 of 1657; closed 0 of 2565 |
| Transfer | PASS | 1.465 | 160,167 pulses/s, 5.248 GFLOP/s | dyno 0 of 3486; closed 0 of 3261 |
| Episode | PASS | 1.480 | 398,439 pulses/s, 13.056 GFLOP/s | dyno 0 of 3486; closed 0 of 3261 |

Gold free-run was 518,493 pulses/s. Transfer free-run was 233,722 pulses/s, 7.659 GFLOP/s. Episode free-run was 588,665 pulses/s, 19.289 GFLOP/s. All three admitted the table. All three finished with `plant=0`. Gold side count and mapped pulses agreed, gap 0.

Gold CHECK mean Z is 0.071 under the 1.5 target. Transfer is 0.035 under. Episode is 0.020 under. No gain was changed from these means.

The Episode closed loop printed the 2 ms hold and cleared it, twelve lines, count still 28. It did not release to the launch. The previous silence-plant Episode check printed none of those lines. Empty windows stayed 0.

## A slowdown that stays above one quarter of `rate_ref`

These runs set `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US` and left the hold on. The plant rule needs pulses still arriving, the command already at the 82-block launch, silence state 0, and `rate_ema` below one quarter of `rate_ref` for 0.25 s.

| Hold | `rate_ref` | Rate after the hold | Quarter of `rate_ref` | `[PLANT]` | Count after the hold | Z after the hold |
|---|---|---|---|---|---|---|
| 200 µs, 18 s probe | 519,233 | about 311,000 at 18 s, 60 SMs | 129,808 | no | left the launch | about 1.67 |
| 400 µs, 18 s probe | 523,063 | about 239,000 at 18 s, 69 SMs | 130,766 | no | left the launch | about 2.19 |
| 600 µs, 25 s | 493,521 | 199,251 over the last 10 s, mean 73.6 SMs | 123,380 | no | left the launch at 3.026 s | 2.479 over the last 10 s |
| 800 µs, 18 s probe | 502,050 | about 181,000 at 18 s, 78 SMs | 125,513 | no | left the launch | about 2.77 |

The 600 µs run is the scored case. Last-10 s mean Z was 2.479, and none of those samples sat inside the 0.08 band. The count ranged from 71 to 80. `plant=0`. Empty windows 0. Side gap 0. The integral was on its rail for most of the run.

The old table still sets the feed-forward count near 54 SMs, and the compiled integral correction is 3.28 SMs. After this slowdown the rate at that count is far below `rate_ref` / 1.5, so Z stays well above 1.5. The PI adds SMs, but the count it can reach from the old table is still short of the launch, and the rate at that count is still too low for Z = 1.5. On the 600 µs run the count returned to 82 at 3.010 s and left again at 3.026 s. The plant timer requires the launch, so those 16 ms did not start a recalibration. The rate while the count was climbing through that moment was already above one quarter of `rate_ref`. A slowdown that stays above one quarter of `rate_ref` is left on the old calibration, and this loop does not bring Z back to 1.5.

The 200 µs to 800 µs probe rates are the 1 s telemetry samples. The 600 µs last-10 s figures are from the CSV.

## The quarter threshold

A 1200 µs hold sits on the threshold. On the first 18 s probe, `rate_ref` was 522,309 pulses/s, so one quarter was 130,577. The 1 s samples stayed at 82 SMs, with rate between about 125,000 and 133,000. `[PLANT]` did not print. `plant=0`. Whole-run mean Z was 4.069. The rate crossed the quarter line and came back, so the 0.25 s timer did not finish.

A later 25 s run at the same hold did finish that timer. `rate_ref` was 524,150.4. `[PLANT]` printed at `rate_ema` 129,940.8. The second `rate_ref` was 128,346.4. The half-launch rate was 56,703.9, and the scatter was 9,489.6. The drop, 71,642.5, was larger than the scatter. Admission printed `admit=1`. From 4 s after the new `rate_ref` through the end, mean Z was 1.4999, 97.7 percent of samples were inside the 0.08 band, and the mean count was 58.8 SMs. `plant=1`. Empty windows 0. Side gap 0.

## A milder slowdown that re-admits

These holds slowed the admitted plant below one quarter of `rate_ref`, and the fresh table still had a slope larger than its scatter. Each one printed `[PLANT]`, measured `rate_ref` and the table again, and admitted the new table. The closed loop then ran on the slower plant.

The score is the CSV from 4 s after the new `rate_ref` through the end of the run. The whole-run STATS mean includes the collapse and the recalibration, so it is not the re-close score.

| Hold | First `rate_ref` | Second `rate_ref` | Half rate | Scatter | Drop minus scatter | Mean Z | In band | Mean count |
|---|---|---|---|---|---|---|---|---|
| 1600 µs, 18 s | 519,963.5 | 97,279.9 | 43,973.4 | 6,811.2 | 46,495.3 | 1.5028 | 98.4% | 58.1 |
| 2000 µs, run a, 40 s | 511,604.8 | 74,337.7 | 34,504.9 | 8,534.7 | 31,298.1 | 1.4893 | 83.4% | 57.7 |
| 2000 µs, run b, 40 s | 523,087.9 | 74,681.6 | 35,424.8 | 8,978.1 | 30,278.7 | 1.4931 | 83.9% | 57.7 |
| 4000 µs, 40 s | 528,211.1 | 40,420.8 | 19,475.0 | 1,969.0 | 18,976.8 | 1.4916 | 91.1% | 56.7 |

On every row admission printed `admit=1` on the second table. The second `rate_ref` stayed in place for the rest of the run. Empty windows were 0. Side gap was 0. End state was `silence=0` and `plant=1`.

The 1600 µs run held mean Z 0.003 above 1.5. The two 2000 µs runs held mean Z 0.011 and 0.007 under 1.5. The 4000 µs run held mean Z 0.008 under 1.5. The 2000 µs body spent more of the re-closed window outside the 0.08 band than the 1600 µs or 4000 µs bodies. Mean Z still sat next to 1.5 on both 40 s runs.

The 2000 µs and 4000 µs units are at or above the 2 ms hold, so the closed loop printed the hold and cleared it on nearly every unit. The 1600 µs probe printed that hold 20 times. None of these runs released to the launch as silence. The chatter did not stop the re-close.

## The plant speeds back up

Two 40 s runs used the new switch. Each set a 2000 µs hold after admission, then cleared that hold 16 s after it was armed. The clear is the speed-up: the unit returns to the normal Gold length, and the plant returns toward the rate calibration first saw.

| Run | First `rate_ref` | Second `rate_ref` | Second admission | Before the clear, mean Z | After the clear, mean Z | After the clear, count | After the clear, rate |
|---|---|---|---|---|---|---|---|
| a | 499,266.3 | 73,867.5 | `admit=1`, scatter 9,639.4 | 1.4900, 83.0% in band, 57.6 SMs | 0.3268 | 37.9 | 226,322 pulses/s |
| b | 528,646.7 | 74,042.9 | `admit=1`, scatter 10,349.1 | 1.4829, 80.7% in band, 57.6 SMs | 0.3127 | 38.0 | 237,393 pulses/s |

The before-clear score is 4 s after the new `rate_ref` until 0.2 s before the rate jumped. The after-clear score starts 2 s after that jump and runs to the end. On both runs `rate_ref` stayed at the slow value after the clear. `[PLANT]` printed once, for the slowdown. It did not print again. Empty windows were 0. Side gap was 0. `plant=1`.

The plant rule watches a collapse. A speed-up raises the rate, so the rule does not recalibrate. Z is `rate_ref` / rate. With `rate_ref` still about 74,000 and the recovered plant near 230,000 pulses/s, Z fell to about 0.32. The target is 1.5, so the PI reduced the count. It stopped near 38 SMs and stayed there for the rest of the run. Mean Z stayed near 0.32. The 0.08 band was empty.

The stop near 38 SMs matches the law on the slow table. That arithmetic is modelled from the measured table, the measured Z, and the unchanged gains. On run a the second table set `n_ff` 58.2 and `sms_per_u` 26.7, and the integral clamp printed 1.537. After the clear the measured mean Z was 0.3268, so the error was about 1.173. Kp 0.55 times that error, plus Ki 0.08 times the railed integral, times 26.7 SMs per unit, is about 20.5 SMs. 58.2 minus 20.5 is 37.7, which rounds to 38. The measured count sat at 37 or 38. Run b printed `n_ff` 58.6, `sms_per_u` 26.8, and clamp 1.528, and the count sat at 38. The integral was on the rail in both runs. The loop was still trying to reduce the count. The slow table's gain and the railed integral together did not command a count low enough to bring the recovered rate down to `rate_ref` / 1.5.

## What this does not show

The hold is a test body. It is not a workload that chose a longer unit of its own. The speed-up is that same body returning to the normal unit length.

A slowdown that stays above one quarter of `rate_ref` is left on the old calibration. On this card that left Z near 2.5 at 600 µs, and the compiled authority from the old table did not restore 1.5.

A speed-up after a successful re-admit is also left on the calibration then in force. On these two runs that left Z near 0.32. The plant rule does not treat a faster plant as a plant change.

The 1200 µs hold is a boundary. One 18 s probe did not recalibrate. One 25 s run did, and then re-closed.

No result here is a reason to merge this branch to `main`.
