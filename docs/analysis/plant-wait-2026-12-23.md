# The 4 s plant-change wait, and the 1200 µs boundary, 2026-12-23

Branch `test-results/2026-12-23_plant-wait`, started from `31ea775`. Worktree `/tmp/gputronic-plant-wait`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-23_plant-wait/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 32 °C to 58 °C. Kp 0.55, Ki 0.08, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, and `total_work_pulses` were not changed. The plant-change law was not changed. This branch is not merged to `main`.

The thirty-second pass asked for two measurements of the rule added on `31ea775`. That rule waits 4 s after each admission. After that, if Z stays more than 0.40 away from the request for 1.0 s, the controller prints `[PLANT]` with `reason=z` and measures the plant again. The collapse rule still runs during the wait, and it still needs the launch and a rate below one quarter of `rate_ref`.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## What changed

The law is the one from `31ea775`. `make host-check` printed `host-check PASS`.

The first-admission wait and the 1200 µs hold used the switches already on that branch. A change inside the wait after a re-admission needed two further test-only switches, both off when unset. `GPUTRONIC_UNIT_HOLD_READMIT_CLEAR_S` clears the after-calibration hold that many seconds after the second admission. `GPUTRONIC_UNIT_HOLD_READMIT_RESTORE_S` writes that hold back after the same second admission. A later admission does not repeat them. Those switches do not change the controller.

## Gates

These are hardware runs. The checks command Z = 1.5. Mean Z is the CHECK window.

The first set is the plant-gaps binary, before the re-admission switches:

| Check | Result | Mean Z | Closed rate | Empty windows |
|---|---|---|---|---|
| Gold | PASS | 1.449 | 385,819 pulses/s | dyno 0 of 1657; closed 0 of 2565 |
| Transfer | PASS | 1.518 | 181,074 pulses/s, 5.933 GFLOP/s | dyno 0 of 3486; closed 0 of 3262 |
| Episode | PASS | 1.467 | 461,995 pulses/s, 15.139 GFLOP/s | dyno 0 of 3486; closed 0 of 3260 |

The second set is the final binary, after the re-admission switches:

| Check | Result | Mean Z | Closed rate | Empty windows |
|---|---|---|---|---|
| Gold | PASS | 1.422 | 386,523 pulses/s | dyno 0 of 1656; closed 0 of 2563 |
| Transfer | PASS | 1.417 | 178,065 pulses/s, 5.835 GFLOP/s | dyno 0 of 3486; closed 0 of 3261 |
| Episode | PASS | 1.426 | 472,482 pulses/s, 15.482 GFLOP/s | dyno 0 of 3487; closed 0 of 3261 |

On the final binary, Gold free-run was 565,895 pulses/s. Transfer free-run was 255,196 pulses/s, 8.362 GFLOP/s. Episode free-run was 683,675 pulses/s, 22.403 GFLOP/s. All three admitted the table. All three finished with `plant=0`. The Z rule did not recalibrate any of the checks.

Gold CHECK mean Z on the final binary is 0.078 under the 1.5 target. Transfer is 0.083 under. Episode is 0.074 under. The gates still passed. No gain was changed from these means.

## A slowdown that starts and ends inside the 4 s wait

Three runs set `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US=600`. Two cleared that hold 2.0 s after it was armed. One cleared it 3.0 s after it was armed. Admission is about 3.3 s into the run, so the 4 s wait ends about 7.3 s into the run. In every run the hold was gone before that wait ended.

Neither rule fired. `plant=0`. The collapse rule did not see a rate below one quarter of `rate_ref` at the launch. When the Z rule started watching, Z was already back inside 0.40 of 1.5. The original `rate_ref` stayed in force.

| Run | First `rate_ref` | Clear | Last 10 s, mean Z | Last 10 s, in band | Count |
|---|---|---|---|---|---|
| clear 2.0 s, a | 568,095.1 | 2.0 s | 1.4183 | 31.6% | 53.2 SMs |
| clear 2.0 s, b | 589,677.3 | 2.0 s | 1.4240 | 31.8% | 55.9 SMs |
| clear 3.0 s | 599,237.9 | 3.0 s | 1.4195 | 35.5% | 54.3 SMs |

During the hold, Z sat near 2.6 and the count rose into the 70s. After the clear, Z returned toward 1.5 within about a second. The last-10 s means sit a little under this session's Gold CHECK means, and the 0.08 band fraction is low for that reason. They are the ordinary Gold closed loop on the original table. They are not the 2.479 that the same 600 µs hold left on 21 December, when the hold stayed on and the old rule did not recalibrate.

The loop came back toward Z = 1.5 on its own. A 600 µs slowdown that ends inside the wait does not need a recalibration, because the plant that remains is the plant the first table already describes.

## The same wait after a re-admission

The existing clear switch arms only once, so it cannot place a new change inside the wait after a re-admission. The two re-admission switches did that.

Each run set a 2000 µs hold after the first admission. The collapse rule caught that slowdown, the slow table admitted, and the closed loop re-closed near Z = 1.5. Two seconds after that second admission, still inside the new 4 s wait, the hold was cleared and the plant sped up. Z fell near 0.31.

On three runs the hold was written back 3.5 s after the second admission, still inside the wait. The plant was slow again before the Z rule started watching. No second `[PLANT]` printed. `plant=1`. After the restore, Z returned toward 1.5 on the slow table.

| Run | Slow `rate_ref` | Last 8 s, mean Z | Last 8 s, in band | Count |
|---|---|---|---|---|
| pulse a | 79,101.2 | 1.5202 | 86.1% | 56.4 SMs |
| pulse b | 80,122.6 | 1.5134 | 88.6% | 57.3 SMs |
| pulse c, final binary | 79,715.7 | 1.5305 | 84.1% | 56.4 SMs |

Pulse a and pulse b ran before the later-admission guard. That guard does not affect a run that never reaches a third admission. Pulse c is the same test on the final binary.

On two further runs the hold stayed cleared. The speed-up started inside the wait and then remained. The Z rule waited out the 4 s, then printed `[PLANT]` with `reason=z`. The third table admitted, and the closed loop re-closed toward Z = 1.5.

| Run | Slow `rate_ref` | Z at the print | Third `rate_ref` | From 4 s after the third `rate_ref`, mean Z | In band | Count |
|---|---|---|---|---|---|---|
| speed-up c | 79,099.2 | 0.347 | 556,222.0 | 1.4518 | 68.9% | 51.3 SMs |
| speed-up d | 79,595.9 | 0.325 | 526,783.1 | 1.4511 | 67.6% | 51.6 SMs |

Both finished with `plant=2`, empty windows 0. A speed-up that begins during the wait after re-admission is caught once the wait ends, provided the speed-up is still there.

Two earlier speed-up runs, a and b, used a first version of the re-admission switch that cleared the hold again after the third admission. The hold was already clear, so that extra write did not change the plant. Those two runs also printed `reason=z` and re-closed near Z = 1.45. The scored speed-up runs are c and d, on the final binary.

The 2000 µs hold still produces the 2 ms silence chatter recorded on 21 December. The count did not release to the launch. Empty windows stayed 0.

## The 1200 µs boundary

Three 30 s runs set `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US=1200` and left the hold on. On 21 December this hold sat on the collapse threshold: one 18 s probe did not recalibrate, and one 25 s run did.

On this binary every run recalibrated, re-admitted, and re-closed. Which rule fired was not the same each time.

| Run | First `rate_ref` | Quarter | Rule | Second `rate_ref` | From 4 s after the second `rate_ref`, mean Z | In band | Count |
|---|---|---|---|---|---|---|---|
| a | 546,975.2 | 136,743.8 | collapse | 133,349.8 | 1.4637 | 99.9% | 60.0 SMs |
| b | 563,924.3 | 140,981.1 | collapse | 133,395.9 | 1.4638 | 99.4% | 59.9 SMs |
| c | 537,251.4 | 134,312.9 | z | 133,023.6 | 1.4645 | 99.6% | 60.0 SMs |

Runs a and b printed `[PLANT]` before the 4 s telemetry line, with `reason=collapse`. The new `rate_ref` was in force at 5.236 s and 5.059 s. Run c stayed near the quarter line. At 4 s the rate was 136,306, above one quarter of 537,251.4. At 6 s it was 123,429, below that line, and at 7 s it was 134,698, above it again. The 0.25 s collapse timer did not finish. The Z rule then printed `[PLANT]` with `reason=z`, `rate_ema` 132,123.8, and Z 4.094. The new `rate_ref` was in force at 9.802 s.

The difference between the runs is which rule fired, and how long the first table stayed in force. The outcome after that was the same: the slow table admitted, and the closed loop held Z next to 1.46 with the count at 60 SMs. On 21 December the same hold could miss. On this binary the Z rule covers the miss.

All three finished with `plant=1`, empty windows 0, and side gap 0.

## What this does not show

The hold is a test body. It is not a workload that chose a longer unit of its own.

A change that starts inside the 4 s wait and is still present after the wait is not the short-hold case. The 23 December 600 µs hold that stayed on was already caught by the Z rule on `31ea775`. The re-admission speed-up above is the same shape after a second admission.

The 4 s wait is still a wait. A plant change that ends before the wait ends is left to the PI, and on these runs the PI brought Z back. A plant change that is still present when the wait ends is left to the Z rule.

No result here is a reason to change the law, and no result here is a reason to merge this branch to `main`.
