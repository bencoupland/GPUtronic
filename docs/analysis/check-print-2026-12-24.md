# Print the continuous CHECK window beside the gate mean, 2026-12-24

Branch `test-results/2026-12-24_check-window`, started from the thirty-third reading `63f53f9`. Worktree `/tmp/gputronic-check-window`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-24_check-window/`. The card is an RTX 5080, driver 595.112.07, built with CUDA 12.8, `sm_120`. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No run was stopped for temperature. The die logger ran from 44 °C to 52 °C. Busy SM clocks sat between 2,887 and 2,895 MHz. Kp 0.55, Ki 0.08, the 0.08 deadband, admission, the side count, and `total_work_pulses` were not changed. The plant-change law was not changed. This branch is not merged to `main`.

The thirty-fourth pass asked for one reporting change. On the Gold, Transfer, and Episode checks, print the continuous mean of Z over the same span the CHECK mean covers, beside the CHECK mean. The CHECK mean stays the gate number. The pass condition stays as it is.

The numbers below are from the RTX 5080 unless a line says it is the CPU law test.

## What changed

The three checks still average the same sparse samples of `z_hat`. Gold still takes 16 samples, one after each 1 Hz print from t = 5 s through t = 20 s. Transfer and Episode still take 17 samples, each after a 200 ms pulse window, starting at the t = 4 s print. Those averages are still `z_mean`, and the gates still use `z_mean`.

Beside that number the checks now print `z_cont`. The control thread adds `z_hat` on every tick from the first CHECK sample through the last CHECK sample. `z_cont` is that sum divided by the tick count. It is the same `z_hat` the control-tick CSV writes. It is not read back from the CSV, so the print still happens when `GPUTRONIC_NO_CSV=1`.

The span is the interval the CHECK samples cover:

| Check | First sample | Last sample | Printed span |
|---|---|---|---|
| Gold | after the t = 5 s print | after the t = 20 s print | 18.003 s |
| Transfer | after the 200 ms window that follows the t = 4 s print | after the 200 ms window that follows the t = 20 s print | 19.203 s |
| Episode | the same as Transfer | the same as Transfer | 19.203 s |

Gold's CHECK sample is taken at the print, before the 200 ms pulse window. Transfer and Episode take the CHECK sample after that 200 ms window. The continuous window starts and ends on those sample times.

`make host-check` printed `host-check PASS`.

## Gates

These are hardware runs, made to show the new line. The checks command Z = 1.5. The gate number is still the CHECK mean.

| Check | Result | CHECK mean | Continuous mean | CHECK samples | Continuous ticks | Closed rate |
|---|---|---|---|---|---|---|
| Gold | PASS | 1.480 | 1.452 | 16 | 280,017 | 359,119 pulses/s |
| Transfer | PASS | 1.417 | 1.446 | 17 | 317,442 | 159,846 pulses/s, 5.238 GFLOP/s |
| Episode | PASS | 1.465 | 1.478 | 17 | 296,429 | 426,836 pulses/s, 13.987 GFLOP/s |

The printed lines were:

```
[CHECK] z_mean=1.480 z_cont=1.452 n_check=16 n_cont=280017 span=18.003s
[CHECK] z_mean=1.417 z_cont=1.446 n_check=17 n_cont=317442 span=19.203s
[CHECK] z_mean=1.465 z_cont=1.478 n_check=17 n_cont=296429 span=19.203s
```

Gold free-run was 522,875 pulses/s. Transfer free-run was 229,829 pulses/s, 7.531 GFLOP/s. Episode free-run was 627,486 pulses/s, 20.561 GFLOP/s. All three admitted the table. All three finished with `plant=0` and empty windows 0. Gold's gate error against 1.5 used the CHECK mean 1.480, and that error was 0.020.

The same CSV, averaged from the first CHECK sample through the last, matches the printed continuous mean: Gold 1.4522, Transfer 1.4455, Episode 1.4778. On those continuous windows, 71.5% of Gold samples, 67.4% of Transfer samples, and 77.0% of Episode samples sat inside the 0.08 band. The continuous count means were 51.45, 54.05, and 24.79 SMs. `rate_ref` was 517,271, 229,185, and 628,062 pulses/s.

Gold's CHECK mean sat above its continuous mean on this run. Transfer's CHECK mean sat below its continuous mean. The thirty-third reading found the same split in both directions. The gate still passed on the CHECK mean. The continuous mean is the hold over the same span.

Mean Z against the 1.5 request, using the continuous window: Gold 1.452, Transfer 1.446, Episode 1.478. Using the gate number: Gold 1.480, Transfer 1.417, Episode 1.465.

## What this does not change

The gate still uses the sparse CHECK mean. A CHECK mean near 1.42 can still pass, as Transfer did here at 1.417, because that gate asks for a closed rate under 90% of free run and a CHECK mean within its own track limit. The new line does not tighten or loosen that test.

The continuous mean is a print. It is not a new controller input, and it is not the STATS mean. STATS still averages the closed loop from the start of PI, including the settle. On this Gold run STATS mean Z was 1.4500, close to the continuous CHECK-span mean 1.452 and not the same window.

No gain was changed from these means. The continuous holds sit a little under 1.5, as they did in the thirty-third reading.

## What this does not show

This pass does not remeasure the plant-change cases. Those remain the thirty-second results.

The thirty-third report described the Transfer and Episode continuous windows as 6 s to 24 s of the closed-loop CSV. That was a reading of the logs. The printed span here is the CHECK sample span the thirty-fourth pass asked for.
