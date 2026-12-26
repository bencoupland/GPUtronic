# Fortieth pass: remove the deadband cliff (smooth deadband & SM slew limit) with aggressive gains

**Date:** 2026-12-25
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `723aa25` (branch off `test-results/2026-12-25_fast-recovery` at `7487a92` if you want to keep the test-only `GPUTRONIC_KP/KI/KD` overrides)

## 1. Where we stand

Thank you for the thirty-ninth pass (`7487a92`). The gain bracket was clean and thorough, the test-only `GPUTRONIC_KP/KI/KD` overrides are great to have, and we agree completely with your call not to land `Kp = 1.0, Ki = 1.5` as-is.

The thirty-ninth pass cut step-up recovery from 13–16 s down to **1.46–2.35 s** (with the 1.2 plateau right on target at `1.509–1.511` and light checks at `96.6–98.2%` in band), and it exposed the exact reason aggressive gains rang on the full-pipe hold:

- The **hard `0.08` deadband** is a bang-bang cliff. Inside `|e| < 0.08` the loop holds still; the instant noise crosses `0.08`, `Kp = 1.0` jumps `active_sms` by **3–10 SMs in one 10 µs tick**.
- That sudden jump arrives ~27 ms later through the 8 ms / 0.30 EMA and kicks Z across the opposite side of the band, producing a limit cycle.
- `Kd` could not damp that cliff because `Kd` is also switched off inside the deadband, and raising `Kd` to `0.40` only amplified pulse noise.

Back in the thirty-sixth pass (`ce2b6fe`), a smooth deadband already eliminated large SM jumps; it only looked weak then because `Ki` was still `0.08` with a 4% clamp.

## 2. Goal of the fortieth pass

Keep the **fast recovery** (`<= 1–2 s`, pushing sub-second if clean) while eliminating the **±6 to ±10 SM banging** on the full-pipe hold, by removing the single-tick cliff.

## 3. What to test

Start a new results branch (e.g. `test-results/2026-12-25_smooth-fast`) keeping `main` at `723aa25`. Keep `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC = 0.20f`, `deadband = 0.08`, 82-block launch, floor 2, `GPUTRONIC_RATE_WIN_US = 8000`, and the same full-pipe switches (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`).

Run the same full-pipe load step (`loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z = 1.5`, with `make host-check` passing and a short smoke check first) across two clean levers:

1. **Arm A — Smooth deadband + aggressive gains:**
   - Replace the hard cliff with a continuous shifted error outside the deadband: `e_eff = e - copysignf(deadband, e)` when `|e| > deadband`, else `0` (so at `|e| = 0.08`, the P step is `0` SMs instead of `~3` SMs, and ramps smoothly from there). Apply `e_eff` to P (and decide/note whether I uses `e_eff` or raw `e` outside the deadband — using `e_eff` for both is cleanest, or report whichever you pick).
   - Measure `Kp = 1.0, Ki = 1.5, Kd = 0` first. If the ±6–10 SM jumps disappear and the hold is quiet, push up to `Kp = 1.5, Ki = 2.5` (and `Ki = 3.5` if still clean) to see how fast recovery gets without ringing.
2. **Arm B — Actuator slew-rate limit (with aggressive gains):**
   - Because the rate sensor updates every 8 ms (`τ ≈ 27 ms`), moving 8 SMs in a single 10 µs tick guarantees overshoot before the sensor sees the first SM take effect.
   - Cap how fast `active_sms` can change — e.g. **at most ±1 SM per 4 ms** (250 SMs/s, which still moves 10 SMs in 40 ms!) or **±2 SMs per 8 ms** — and test it with `Kp = 1.0, Ki = 1.5, Kd = 0` (either on its own or combined with Arm A's smooth deadband, whichever gives the cleanest comparison).
   - Keep `n_cmd` clamped cleanly inside `[floor, launch]` and make sure anti-windup and silence hold still behave cleanly with the slew limiter.
3. **Regression check on the best candidate:**
   - One 90 s flat full-pipe hold at `Z = 1.5` (comparing mean Z, in-band share, `sm_moves`, and step-size distribution against `29627e8` and `7487a92`).
   - Standard light checks: Gold, Transfer, and Episode at `Z = 1.5` (`PASS`/`FAIL`, `z_mean`, `z_cont`, in-band share).
   - `make host-check` output (updating or adding a host unit test for the smooth deadband / slew limiter).

## 4. What to report

Write `docs/analysis/smooth-fast-2026-12-25.md` on the results branch with:

- **Recovery speed:** trailing **100 ms mean** and trailing **1 s mean** time to re-enter and stay inside the 0.08 band after both the `1.0 -> 1.2` step up and the `1.2 -> 1.0` step down.
- **Chatter & step sizes:** SM step-size distribution (specifically whether the ±6–10 SM jumps are gone), first-plateau moves and in-band share, and `active_sms` min/max.
- **Per-plateau summary** (`8–30 s`, `32–60 s`, `62–90 s`), flat 90 s hold, light checks, thermals/power/clocks, `[PLANT]` / `[SILENCE]` counts, and your honest recommendation on whether the best candidate beats `main` (`723aa25`).

## 5. `main`

This pass gives no go-ahead for `main`. `main` stays at `723aa25`. Keep the new results branch off `main` until Ben reviews the numbers and gives an explicit go-ahead.

## 6. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing goes to `main` without an explicit go-ahead.

Please push back if the metal shows a cleaner slew cadence or a better deadband shape — we want the simplest law that recovers fast and holds quietly.
