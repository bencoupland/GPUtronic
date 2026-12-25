# Smooth deadband on the proportional term, 2026-12-24

Branch `test-results/2026-12-24_smooth-deadband`, started from `d682de2`. Worktree `/tmp/gputronic-smooth-deadband`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-24_smooth-deadband/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 43 °C to 66 °C. Kp 0.55, Ki 0.08, Kd 0, the 0.08 deadband, the 82-block launch, floor 2, and the compiled clamp were not changed. Admission, the side count, `total_work_pulses`, the silence rule, and both plant-change rules were not changed. The integral still uses the raw error. This branch is not merged to `main`.

The thirty-sixth pass asked for one change in `gputronic_law_pi_tick`. Outside the deadband, the proportional term now uses the error shifted by the deadband:

```
e_p = e - deadband    if e > 0
e_p = e + deadband    otherwise
u_p = Kp * e_p - Kd * dZ/dt
```

At `|e|` equal to the deadband, `e_p` is 0, so P starts from zero and then ramps. Inside the deadband the count and the integral still hold. The integral still steps by the raw `e * dt`. `make host-check` printed `host-check PASS`. The new host test checks that P is 0 at `|e| == deadband` and that it ramps on both sides. The F-10 note in `README.md` and `docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md` states the shifted P-term. Those two copies match.

The same shift also makes P smaller for every error outside the band, not only at the edge. At `|e| = 0.10`, P used to be `Kp * 0.10`. It is now `Kp * 0.02`. The integral was left on the raw error so this pass changes one term.

The comparison holds are the thirty-fifth full-pipe runs on `d682de2`, scored the same way: continuous Z from 8 s, and the last 60 s. Those runs used the landed law, with P still equal to `Kp * e` as soon as `|e|` reached 0.08.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## Why this change was measured

On the thirty-fifth full-pipe holds, no SM move happened while `|e|` was inside 0.08. On run a, 1,947 of 2,258 moves from 8 s to 90 s happened with `|e|` between 0.08 and 0.12. The median `|e|` at a move was 0.094. Many of those moves were 2 to 4 SMs. That matches a P-term that jumps by about 1.4 SMs as soon as the error leaves the band, on a plant whose `sms_per_u` is about 31.

## Checks

These are hardware runs of the new binary. The checks command Z = 1.5. The gate number is still the CHECK mean. `z_cont` is the continuous mean over the same span. The in-band share is the share of CHECK-span ticks with `|z_hat - 1.5| <= 0.08`, read from the CSV.

| Check | Result | CHECK mean | Continuous mean | Continuous ticks | In 0.08 band | Closed rate | Empty windows |
|---|---|---|---|---|---|---|---|
| Gold | PASS | 1.411 | 1.442 | 296,169 | 50.1% | 379,692 pulses/s | dyno 0 of 1657; closed 0 of 2564 |
| Transfer | PASS | 1.410 | 1.415 | 337,849 | 40.5% | 174,490 pulses/s, 5.718 GFLOP/s | dyno 0 of 3486; closed 0 of 3262 |
| Episode | PASS | 1.510 | 1.458 | 297,651 | 62.0% | 472,912 pulses/s, 15.496 GFLOP/s | dyno 0 of 3486; closed 0 of 3260 |

Gold free-run was 547,621 pulses/s. Transfer free-run was 241,186 pulses/s, 7.903 GFLOP/s. Episode free-run was 690,498 pulses/s, 22.626 GFLOP/s. All three admitted the table. All three finished with `plant=0`. Gold dyno R² was 0.9785. The side count matched the mapped pulses on Gold, `gap=0`. The light checks drew about 68–70 W. The die on those checks stayed at 43–51 °C. No `[SILENCE]` line printed. No `[PLANT]` line printed.

The same CHECK-span scoring on the thirty-fifth logs, landed law:

| Check | CHECK mean | Continuous mean | In 0.08 band |
|---|---|---|---|
| Gold | 1.413 | 1.403 | 36.3% |
| Transfer | 1.447 | 1.454 | 68.3% |
| Episode | 1.474 | 1.459 | 81.1% |

Gold's continuous hold moved closer to 1.5, and more of its ticks sat inside the band. The count on that CHECK span sat at 51–53, against 50–57 on the landed law. Transfer moved the other way: continuous Z 1.415, and 40.5% of ticks in the band, against 1.454 and 68.3%. Episode's continuous mean stayed near 1.46, and the in-band share fell from 81.1% to 62.0%. The gates still passed, because each gate asks for a closed rate under 90% of free-run and a CHECK mean within 0.25 of 1.5. No gain was changed from these means.

## Full-pipe admission

Both 90 s closed loops admitted. `rate_ref` stayed in the 46.5–46.7 million pulses/s group. The 49 million group did not appear. The table has a slope.

| Run | `rate_ref` | Table n=61 / 41 / 20 / 2 | admit | n_ff at Z=1.5 | sms_per_u |
|---|---|---|---|---|---|
| closed 90 s, a | 46,535,764 | 34.46M / 23.85M / 11.68M / 1.13M | 1 | 56.0 | 33.3 |
| closed 90 s, b | 46,664,524 | 34.57M / 23.43M / 11.40M / 1.16M | 1 | 56.3 | 31.2 |

Scatter on those calibrations was 4.64 and 4.84 million pulses/s, smaller than the drop from the full rate to the 41-SM rate.

## Full-pipe closed loop, beside the landed law

Two 90 s closed loops commanded Z = 1.5, with the same full-pipe switches as `d682de2`. Calibration takes the first seconds, so the scored windows start at 8 s. `z_cont` is the mean of `z_hat` on every control tick in that span, read from the CSV. `run` does not print `z_cont`.

Landed law, `d682de2`:

| Run | Window | Continuous mean | Ticks | In 0.08 band | Count | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|
| a | 8–90 s | 1.4656 | 1,353,577 | 67.0% | 55.80 (54–60) | 33.51 | 2,258 |
| a | last 60 s | 1.4665 | 994,559 | 67.5% | 55.78 (54–60) | 33.49 | 1,753 |
| b | 8–90 s | 1.4745 | 1,683,577 | 76.7% | 55.43 (54–59) | 33.28 | 2,691 |
| b | last 60 s | 1.4735 | 1,295,114 | 76.1% | 55.47 (54–59) | 33.31 | 2,078 |

Smooth deadband on P, this branch:

| Run | Window | Continuous mean | Ticks | In 0.08 band | Count | Counted TFLOP/s | SM moves |
|---|---|---|---|---|---|---|---|
| a | 8–90 s | 1.4698 | 1,335,954 | 67.1% | 55.55 (55–58) | 33.27 | 2,305 |
| a | last 60 s | 1.4718 | 976,205 | 71.0% | 55.44 (55–58) | 33.22 | 1,440 |
| b | 8–90 s | 1.4675 | 1,437,398 | 62.7% | 55.70 (55–60) | 33.42 | 2,275 |
| b | last 60 s | 1.4710 | 1,052,309 | 67.7% | 55.57 (55–60) | 33.34 | 1,835 |

STATS mean Z, which includes the settle, was 1.4694 on run a and 1.4670 on run b. The continuous hold still sits a little under 1.5. The mean is the same size as on the landed law.

The count still moved thousands of times. From 8 s to 90 s the move counts were 2,305 and 2,275, against 2,258 and 2,691 on the landed law. The last 60 s moved 1,440 and 1,835 times, against 1,753 and 2,078. The move count did not fall by a large amount.

The size of each move did change. On the landed law, run a from 8 s used steps of 1, 2, 3, and 4 SMs, and run b used steps up to 5 SMs. On this branch, run a used 2,264 steps of 1 SM and 41 steps of 2 SMs. Run b used 2,254 steps of 1 SM and 21 steps of 2 SMs. The 1 s prints still show Z stepping between about 1.41 and 1.65. The command now usually answers that step with one SM.

Run a's count sat at 55–58, against 54–60. Run b's count sat at 55–60, against 54–59. Run a's in-band share stayed near 67% from 8 s, and rose to 71.0% over the last 60 s. Run b's in-band share fell from 76.7% to 62.7%.

On both 90 s runs the busy board drew about 185–186 W, the die sat at 49–64 °C, and the SM clock sat between 2,835 and 2,880 MHz. No sample raised a power or thermal slowdown reason. The longest pulse gap was 6.5 ms on run a and 7.0 ms on run b.

## Silence and plant change

`[PLANT]` did not print. Both runs finished with `plant=0`. Empty 8 ms windows were 0.

Run a printed one hold-and-resume pair. Run b printed two. Each pair entered at a 2 ms gap, kept the count at 55 or 56, and left on the next pulse. None released to 82. The thirty-fifth full-pipe runs each printed five such pairs. The hold still does what it is written to do.

The Z rule did not fire. The collapse rule did not fire.

## What this says

The shifted P-term does what the host test asks. On the full-pipe plant it also changes the size of the SM step: the count now usually moves by one SM, where the landed law often moved by two to four. The mean Z on those 90 s holds stayed near 1.47, at about 185 W.

The count did not sit still. Thousands of one-SM moves remain in 90 s. Run b spent fewer ticks inside the 0.08 band than the landed-law run b. Transfer's continuous mean moved further under 1.5, and fewer of its CHECK ticks sat inside the band. Gold's short check moved the other way.

Nothing in this measurement asks to move Kp or Ki. The integral was not changed. The results branch stays off `main`.

## What this does not show

This pass does not land the change. It does not remeasure the plant-change cases. It does not run the 49 million plant, because that group did not appear. It does not blank the display. A later change to the integral, if one is wanted, is a separate measurement.
