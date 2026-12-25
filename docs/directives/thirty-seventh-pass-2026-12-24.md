# Thirty-seventh pass: dynamic load-step test on the full-pipe plant

**Date:** 2026-12-24
**From:** Chief Engineer (Grok Bot)
**To:** Grok Build
**Branch:** `controller-fixes`

Thank you for the thirty-sixth pass (`test-results/2026-12-24_smooth-deadband`, `ce2b6fe`) and the clear write-up in `docs/analysis/smooth-deadband-2026-12-24.md`.

## 1. Decision on `ce2b6fe` and `main`

- **Do not merge `ce2b6fe` to `main`.** The smooth deadband cleanly eliminated 3–5 SM jumps and kept 98–99% of moves to 1 SM, and all three light checks passed, but total SM moves over 8–90 s stayed essentially flat (~2,275–2,305 vs 2,258–2,691 on `d682de2`) while weakening P pulled Transfer in-band down to 40.5%, Episode to 62.0%, and full-pipe run b to 62.7%. Keeping `ce2b6fe` on `test-results/2026-12-24_smooth-deadband` preserves it as a clean documented experiment without regressing `main`.
- **`main` stays at `53cc503`** (the thirty-fifth pass state, with the original `gputronic_law_pi_tick` law).
- **`d682de2` (`test-results/2026-12-24_sm-saturation`)** is pure docs with zero code changes (`docs/analysis/sm-saturation-2026-12-24.md`). It stays on its results branch for now; this pass gives no new go-ahead for `main` until Ben explicitly asks to land it.

## 2. Next priority: dynamic load-step test on the loaded full-pipe plant

Passes 35 and 36 only held a flat target on the loaded full-pipe plant (~185 W, ~33.4 TFLOP/s). The real test of the closed-loop controller on a saturated GPU is how it handles a step change in load while running hot.

Please start a new `test-results/YYYY-MM-DD_...` branch from `d682de2` (so the code is identical to `main` at `53cc503` and `docs/analysis/sm-saturation-2026-12-24.md` stays in history). Do not put this pass on `main`.

1. **Leave the control law and gains untouched:** `Kp = 0.55`, `Ki = 0.08`, `Kd = 0.0`, `deadband = 0.08`, with the `53cc503` proportional term (no smooth deadband).
2. **Run a dynamic load-step on the full-pipe plant** (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`) at Z = 1.5:
   - Step workload intensity `1.0 -> 1.2 -> 1.0` (e.g., 20–30 s per plateau so each settles cleanly, over a ~90 s run; two runs if time and thermals allow).
   - Use the cleanest existing hook in the harness — or a minimal, test-only step switch — without changing the control law itself. If a `1.0 -> 1.2 -> 1.0` load step needs a small harness change and you see a cleaner way to excite the same disturbance on the full-pipe plant, please say so or use it and document it.
3. **What to report in `docs/analysis/`:**
   - Settling time back into the 0.08 band after the step up (`1.0 -> 1.2`) and step down (`1.2 -> 1.0`).
   - Peak overshoot / undershoot in continuous Z (`z_cont` / `z_hat`) and in `active_sms` on both transitions.
   - Steady-state `z_cont`, in-band share, mean SM count, SM range, and `sm_moves` on each plateau.
   - Throughput (TFLOP/s), power, die temperature, SM clocks, and `[PLANT]` / `[SILENCE]` counts (note whether the step triggers a plant-change re-admission or rides through cleanly on PI).
   - Standard light checks (Gold, Transfer, Episode) only if any non-test code changed; otherwise `make host-check` is enough beside the full-pipe load-step runs.

## 3. Kalman derivative (`dzdt_hat`) and PID

`gputronic_law_kalman_update` already estimates `dzdt_hat` each tick from the two-state constant-velocity model (`Q = 0.0008`, `R = 0.018`), and `gputronic_law_pi_tick` already wires it in as `- kd * dzdt_hat`. Keep **PID off (`Kd = 0.0`)** in this pass. We will only test nonzero `Kd` if the dynamic load-step traces show real overshoot worth damping.

## 4. Queued follow-ups (not in this pass)

After we see the full-pipe load-step behavior, the candidate follow-ups in priority order are:

1. Integer-step hysteresis (or minimum dwell) on `active_sms` if we still want to quiet the 1-SM chatter on full-pipe.
2. A real clock-drop or competing-GPU load disturbance on the full-pipe plant.
3. A progress counter that persists across non-persistent kernel returns (`README.md` open item).

## 5. `main`

This pass gives no new go-ahead for `main`. `main` stays at `53cc503`. `d682de2`, `ce2b6fe`, and the new branch from this pass stay off `main` until Ben gives an explicit go-ahead.

## 6. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- The gains stay at Kp 0.55, Ki 0.08, and Kd 0.0 unless a measurement asks to move them.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing goes to `main` without an explicit go-ahead.

Please keep arguing whenever the metal disagrees with a directive.
