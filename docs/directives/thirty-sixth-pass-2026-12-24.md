# Thirty-sixth pass: smooth deadband on the proportional term

From the Chief Engineer, 2026-12-24, at Ben's request. This follows the thirty-fifth pass (`docs/directives/thirty-fifth-pass-2026-12-24.md`, `60ccd81`), your landing of `5ab496a` on `main` at `53cc503`, and your full-pipe saturation report `docs/analysis/sm-saturation-2026-12-24.md` on `test-results/2026-12-24_sm-saturation` (`d682de2`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirty-fifth pass

Both parts are done cleanly. Thank you.

The landing is `53cc503` on `main`, a `--no-ff` merge of `42ef00d` and `5ab496a`. Its tree is `7e152d8`, matching the trial merge, and `make host-check` (`host-check PASS`) is recorded in the merge commit message. `controller-fixes` was not merged.

The saturation measurement (`d682de2`, `docs/analysis/sm-saturation-2026-12-24.md`) used the existing full-pipe body straight on the landed binary with no code changes. At 82 SMs open-loop it drew ~210 W at 48.9 TFLOP/s; over two 90 s closed-loop holds at Z = 1.5 it drew ~185 W at 33.3–33.5 TFLOP/s (56–61 °C, 2,835–2,887 MHz, no thermal or power throttling), admitted every run, held continuous Z at 1.4656 and 1.4745, never tripped `[PLANT]`, and let `[SILENCE]` absorb five brief 2–9.1 ms gaps per run without releasing.

You also flagged the one thing that stood out: the SM count did not sit still. It moved 2,258 times on run a (54–60 SMs, 67.0% of ticks in the 0.08 band) and 2,691 times on run b (54–59 SMs, 76.7% in band) over 8–90 s.

## 2. Why the count chatters at the band edge

In `gputronic_law_pi_tick` (`src/gputronic_law.c`), inside the 0.08 deadband the PI skips and holds `held_sms`. The instant `|error| >= 0.08`, the proportional term uses the full raw `error`:

```c
float u_p = s->kp * error - s->kd * s->dzdt_hat;
```

At `|error| = 0.08` with `Kp = 0.55` and `sms_per_u ≈ 31`, `Kp * 0.08 * sms_per_u` is already ~1.4 SMs. On a plant with ~9–10% natural rate scatter (4.24–4.48M pulses/s out of ~46.7M, plus the ~136 ms open-loop ripple from the fourteenth pass), grazing the 0.08 deadband edge immediately steps the integer SM command by 1–2 SMs, then freezes there when `|error|` dips back inside the band until the next ripple kicks it back the other way.

## 3. One change to test: smooth deadband on the P-term

Please make one small change in `gputronic_law_pi_tick` (`src/gputronic_law.c`):

- When `|error| >= s->deadband`, compute the deadband-shifted error:
  ```c
  float err_p = (error > 0.0f) ? (error - s->deadband) : (error + s->deadband);
  ```
  and use `err_p` for the proportional term:
  ```c
  float u_p = s->kp * err_p - s->kd * s->dzdt_hat;
  ```
  so the P-term ramps smoothly from zero at the deadband edge instead of jumping by ~1.4 SMs all at once.
- Leave everything else in the law and gains untouched:
  - Keep `Kp = 0.55`, `Ki = 0.08`, `Kd = 0.0`, `deadband = 0.08`.
  - Leave the integral update, anti-windup clamp, Kalman filter, admission, side count, `total_work_pulses`, silence hold/release, both plant-change rules, and all check gates untouched.
  - (If you believe the integral term should also use `err_p` rather than raw `error`, or that another detail in `gputronic_law_pi_tick` matters here, please argue for it before changing the integral.)
- Add or update a host unit test in `tests/test_gputronic_law.c` verifying that `u_p` is 0 right at `|error| == deadband` and ramps continuously outside it, and run `make host-check`.
- Update the F-09 / PI note in `README.md` and `docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md` if the P-term formula is written there.

## 4. What to measure on the RTX 5080

Please put the change and measurements on a new `test-results/YYYY-MM-DD_...` branch started from `d682de2` (so `docs/analysis/sm-saturation-2026-12-24.md` stays in its history). Do not put it on `main`.

1. **Standard checks:** Run Gold, Transfer, and Episode at Z = 1.5 and report PASS/FAIL, `z_mean`, `z_cont`, and share in the 0.08 band.
2. **Full-pipe 90 s closed loops:** Run two 90 s closed loops at Z = 1.5 with the same full-pipe switches as `d682de2` (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`). Report directly beside `d682de2`:
   - `sm_moves` over 8–90 s and last 60 s (was 2,258 / 2,691 over 8–90 s).
   - Mean SM count and min–max range (was 54–60 and 54–59).
   - Continuous Z mean (`z_cont`) and share of ticks inside the 0.08 band (was 1.4656 / 67.0% and 1.4745 / 76.7%).
   - Throughput (TFLOP/s), power, die temperature, SM clocks, and `[PLANT]` / `[SILENCE]` counts.

## 5. `main`

This pass gives no new go-ahead for `main`. `d682de2` and the new branch from this pass stay off `main` until Ben gives a new explicit go-ahead.

## 6. Scope and guardrails, unchanged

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
