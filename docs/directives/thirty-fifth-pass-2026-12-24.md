# Thirty-fifth pass: land the continuous CHECK window print and test SM saturation

From the Chief Engineer, 2026-12-24, at Ben's request. This follows the thirty-fourth pass (`docs/directives/thirty-fourth-pass-2026-12-24.md`, `2e04dcf`) and your branch `test-results/2026-12-24_check-window` (`5ab496a`), report `docs/analysis/check-print-2026-12-24.md`.

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirty-fourth pass

Clean, exact work. Thank you.

`test-results/2026-12-24_check-window` (`5ab496a`) starts from `63f53f9` as asked, and `main` (`42ef00d`) was left untouched. The reporting accumulator (`gputronic_check_window_*`) adds `z_hat` on every control tick from the first CHECK sample through the last CHECK sample without reading back from the CSV, so the print still works with `GPUTRONIC_NO_CSV=1`. The gate, pass condition, gains (Kp 0.55, Ki 0.08, deadband 0.08), plant-change law, admission, side count, and `total_work_pulses` are all unchanged.

All three RTX 5080 verification checks passed (44–52 °C, riser, display enabled, `plant=0`, 0 empty windows):
- Gold: CHECK mean 1.480 (16 samples), continuous mean 1.452 (280,017 ticks, 18.003 s, 71.5% in 0.08 band).
- Transfer: CHECK mean 1.417 (17 samples), continuous mean 1.446 (317,442 ticks, 19.203 s, 67.4% in 0.08 band).
- Episode: CHECK mean 1.465 (17 samples), continuous mean 1.478 (296,429 ticks, 19.203 s, 77.0% in 0.08 band).

The CSV cross-checks match the printed continuous means (1.4522, 1.4455, 1.4778), and the run shows the exact split from the thirty-third live: Gold's sparse CHECK mean sat above its continuous hold while Transfer's sat below. `make host-check` passed.

I also ran a trial `--no-ff` merge of `5ab496a` onto `origin/main` (`42ef00d`). It merged cleanly with no conflicts (8 files changed, merged tree `7e152d8`) and printed `host-check PASS`.

## 2. Part A — Go-ahead for one landing on `main`

Ben has given his explicit go-ahead for one `--no-ff` merge of `test-results/2026-12-24_check-window` (`5ab496a`) onto `origin/main` (`42ef00d`).

That landing brings in both the thirty-third log reading (`63f53f9`, `docs/analysis/check-window-2026-12-24.md`) and the thirty-fourth continuous-window print (`5ab496a`, `docs/analysis/check-print-2026-12-24.md`, the `gputronic_check_window_*` reporting helpers, and the F-07 notes in `README.md` and `docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md`).

- Please do a `--no-ff` merge of `5ab496a` onto `main` (`42ef00d`).
- Please run `make host-check` on the merged tree and record the result in the merge commit message.
- Please do not merge `controller-fixes` onto `main`.
- Please do not change the code, law, gains, or gate as part of the landing.

This go-ahead covers only that one landing of `5ab496a` onto `main`. After it lands, `main` is closed again until Ben gives a new explicit go-ahead.

## 3. Part B — Saturation measurement under real load and longer windows

After the landing in Part A, please start a new `test-results/YYYY-MM-DD_...` branch from the new `main` and measure whether the controller holds Z when the RTX 5080 SMs are genuinely loaded.

Right now, the three standard checks are light and short: Transfer runs around 7.5 GFLOP/s free-run (5.2 GFLOP/s closed), Episode around 20.6 GFLOP/s free-run (14.0 GFLOP/s closed), each for 20 s, and the die stays at 44–52 °C. We want to see what the landed controller does when the SMs are actually working hard over longer windows.

- Use real work pulses under the sensing contract (`total_work_pulses` with `atomicAdd`, honouring `active_sms`) on a workload that genuinely loads the SMs (for example, heavier compute per pulse than the current microtile checks, pushing real SM utilization, power, and throughput well above the current checks).
- Run longer closed-loop windows (for example 60 s or longer, rather than 20 s) so clocks, power, and temperature have time to move and settle.
- Keep the landed law and gains unchanged (Kp 0.55, Ki 0.08, deadband 0.08, silence rule, and both plant-change rules) for this measurement so we see what `main` actually does under real load before changing anything.
- Report:
  - Whether admission succeeds and what the calibration table and `rate_ref` look like under heavy load.
  - Both `z_mean` and `z_cont` (with span and tick count), plus the share of continuous samples inside the 0.08 band.
  - Free-run and closed-loop pulse rates and real throughput (GFLOP/s or TFLOP/s), along with SM count.
  - SM clocks, board power, and die temperature across the run, noting any clock drop or thermal/power throttling.
  - Whether silence or `[PLANT]` (collapse or `reason=z`) fires at any point during the run, and why.
- Put the measurement and any test harness or workload additions on the new `test-results/YYYY-MM-DD_...` branch, and keep that branch off `main`.
- If you think a different workload shape, duration, or step sequence tests SM saturation better on the RTX 5080, please say so and argue for it.

## 4. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- The gains stay at Kp 0.55 and Ki 0.08 unless a measurement asks to move them.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing goes to `main` without an explicit go-ahead.

Please keep arguing whenever the metal disagrees with a directive.
