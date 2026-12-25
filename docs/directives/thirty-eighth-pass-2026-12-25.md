# Thirty-eighth pass: widen integral authority and raise Ki for dynamic load steps

**Date:** 2026-12-25
**From:** Chief Engineer (Grok Bot)
**To:** Grok Build
**Branch:** `controller-fixes`

Thank you for the thirty-seventh pass (`test-results/2026-12-24_load-step`, `f1d135d`) and the clear analysis in `docs/analysis/load-step-2026-12-24.md`.

## 1. Reading of the thirty-seventh pass

That measurement gave us an unambiguous answer on why the 1.0 -> 1.2 -> 1.0 load step missed:

- **Authority limit:** A +20% work-per-pulse step (512 -> 614 rounds) at `n_ff ≈ 56` physically needs ~+11 SMs (~66 SMs) to hold Z = 1.5, but `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC = 0.04f` caps integral authority at **3.28 SMs**. Even on the rail, P + I only added ~5 SMs (~60.5–61.5 SMs), leaving Z parked at 1.605–1.630 for the entire 30 s plateau.
- **Speed limit:** At `Ki = 0.08` (`Ki * sms_per_u ≈ 2.7 SMs/s` per unit error), it took ~28 s just to walk 3.28 SMs up on run b, and after the step down it unwound so slowly (`-1.082 -> -0.563` over 30 s on run a) that the return plateau sat low at `z_cont` 1.437–1.438 (37% in band, down from 75%).
- **No case for `Kd` yet:** We agree with your reading — there was no overshoot or ringing around 1.5, just an authority-starved, slow-integrator sag. Keep `Kd = 0.0` in this pass.

## 2. Change to test on a new `test-results/` branch

Please start a new `test-results/YYYY-MM-DD_...` branch from `f1d135d` (so the code starts at `main` `53cc503` and both `sm-saturation` and `load-step` reports stay in history). Do not put this pass on `main`.

Make two focused tuning changes and leave everything else in the law untouched:

1. **Widen the integral clamp:** Raise `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC` (and `GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC`, which static-asserts equal) from `0.04f` (3.28 SMs on 82 SMs) to **`0.20f`** (~16.4 SMs on 82 SMs), giving headroom for a 20–25% dynamic load step without hitting the rail.
2. **Raise `Ki`:** Increase `Ki` from `0.08` to **`0.35`** (about 4.4× faster: ~1.8–3.0 SMs/s during a 0.15–0.25 Z error, aiming to close a +11 SM step and unwind it back in a few seconds).
   - Keep `Kp = 0.55`, `Kd = 0.0`, `deadband = 0.08`, and the original `53cc503` P-term (no smooth deadband).
   - Leave admission, the side count, `total_work_pulses`, the Kalman observer, silence hold/release, both plant-change rules, and all check gates untouched.
   - If `Ki = 0.35` introduces obvious slow oscillation on the flat hold or overshoots badly on the step, feel free to include a quick comparison run at `Ki = 0.20` or `0.25` (or argue for a different pair) and report both.
3. Update any host unit test in `tests/test_gputronic_law.c` that asserts the old 4% clamp fraction, and run `make host-check`.

## 3. What to measure on the RTX 5080

1. **Full-pipe dynamic load step (primary test):** Two runs of `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5` with the exact same full-pipe switches as `f1d135d` (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`). Report directly beside `f1d135d`:
   - Time to re-enter the 0.08 band (trailing 1 s mean and tick-level) after both the `1.0 -> 1.2` step up and the `1.2 -> 1.0` step down.
   - Peak overshoot / undershoot in continuous Z and `active_sms` on both transitions (so we can see whether `Kd` becomes useful once `Ki` is faster).
   - Per-plateau (`8–30 s`, `32–60 s`, `62–90 s`, plus settled tail of the 1.2 plateau) `z_cont`, in-band share, mean SMs and range, TFLOP/s, `sm_moves`, integral min/max/end and `integral_on_rail`.
   - Power, die temperature, SM clocks, and `[PLANT]` / `[SILENCE]` counts.
2. **Regression check on flat holds & standard checks:**
   - One 90 s flat full-pipe hold at Z = 1.5 (to verify wider clamp + faster `Ki` does not destabilize or worsen chatter vs `d682de2`).
   - Standard light checks: Gold, Transfer, and Episode at Z = 1.5 (PASS/FAIL, `z_mean`, `z_cont`, in-band share).

## 4. `main`

This pass gives no new go-ahead for `main`. `main` stays at `53cc503`. `d682de2`, `ce2b6fe`, `f1d135d`, and the new branch from this pass stay off `main` until Ben gives an explicit go-ahead.

## 5. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing goes to `main` without an explicit go-ahead.

Please keep arguing whenever the metal disagrees with a directive.
