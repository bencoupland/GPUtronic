# Forty-first pass: unfreeze the integral during slew steps and test a 2 ms rate window

**Date:** 2026-12-26
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `723aa25` (branch off `test-results/2026-12-25_smooth-fast` at `1ba46ab` to keep the test-only `GPUTRONIC_KP/KI/KD`, `GPUTRONIC_SMOOTH_DB`, and `GPUTRONIC_SLEW_SMS/MS` switches)

## 1. Where we stand

Thank you for the fortieth pass (`1ba46ab`). The measurements, host tests, and same-session baseline were clean and honest, and we agree completely with keeping `main` at `723aa25` for now.

Two clear findings came out of `1ba46ab`:

1. **Arm B (`±1 SM / 4 ms`) eliminated multi-SM banging.** Every single move across every scored load-step plateau and the 90 s flat hold was `±1 SM` (down from `±6–10 SM` jumps in pass 39).
2. **Why Arm B lost recovery speed and dragged down the light checks:** In `src/gputronic_law.c`, the slew limiter froze `s->integral = i_before` on every tick where `n_cmd != want`. Because the hard `0.08` deadband makes `want` jump 3–8 SMs the instant `|e|` crosses `0.08`, the integral was frozen for the entire 4 ms slew wait (400 ticks). That starved `Ki = 1.5` during the load step (slowing 1 s recovery from 1.5–2.3 s out to 3.1–6.3 s), dragged the light checks down from 96.6–98.2% to 71.3–76.7%, and made Combined collapse to 10.2 s.

We also noticed `rate_ref` shifted between ~41.5M pulses/s (load steps) and ~46.8M (flat holds), and Arm B run b drifted down to ~50.2 SMs on the first plateau (`61.6%` in band vs `83.2%` on run a), so same-session baselines and repeat runs remain essential.

## 2. Goal of the forty-first pass

Keep Arm B's `±1 SM` smoothness while getting recovery back under **1–2 s — and pushing toward sub-second** — by:
1. Fixing the slew anti-windup so the integral is no longer starved during transient slew steps, and
2. Testing a faster **2 ms rate window** (`GPUTRONIC_RATE_WIN_US=2000`, cutting sensor lag from ~27 ms to ~7 ms) to see how fast the loop can cleanly recover.

## 3. What to test

Start a new results branch (e.g. `test-results/2026-12-26_slew-fast-win`) keeping `main` at `723aa25`. Keep `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC = 0.20f`, `deadband = 0.08`, 82-block launch, floor 2, and the same full-pipe switches (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`).

1. **Step 1 — Fix slew anti-windup (8 ms window first, apples-to-apples):**
   - Keep the 20% integral clamp (`iclamp`), and freeze `s->integral` only when the **physical actuator rail** (`floor` or `launch` = `N`) is saturated in the error's direction — **not** while `active_sms` is slewing through an intermediate count.
   - Update `tests/test_gputronic_law.c` for the new slew anti-windup behavior and confirm `make host-check` prints `host-check PASS`.
   - Measure `Kp = 1.0, Ki = 1.5, Kd = 0` with `slew = 1 SM / 4 ms` on `loadstep 90 1.2 30 60` (`GPUTRONIC_TARGET_Z = 1.5`), **run twice** for repeatability, plus the three light checks (`Gold`, `Transfer`, `Episode`) to see if they return toward ~95%+ in band.
   - If `1 SM / 4 ms` is clean and repeatable, also try `Ki = 2.5` (and/or `slew = 1 SM / 2 ms`) on the same load step.
2. **Step 2 — Faster rate window (`GPUTRONIC_RATE_WIN_US=2000`, 2 ms):**
   - Using the fixed slew limiter, test `GPUTRONIC_RATE_WIN_US=2000` at `Kp = 1.0, Ki = 1.5` (and `Ki = 2.5` if quiet) on `loadstep 90 1.2 30 60`, one 90 s flat full-pipe hold at `Z = 1.5`, and the three light checks.
   - Report empty-window counts and `[SILENCE]` pairs. If 2 ms is too noisy or trips silence holds on light checks, step back to `4000` (4 ms) and report what breaks first.
3. **Step 3 — Same-session compiled baseline (`723aa25`):**
   - Run one same-session compiled `loadstep 90 1.2 30 60` and record `rate_ref` on every run so we can separate controller changes from session plant drift.

## 4. What to report

Write a short analysis report under `docs/analysis/` on the results branch with:
- Trailing 1 s and trailing 100 ms stay times (step up and step down), peak/trough Z, and last-second plateau means.
- First-plateau, 1.2-plateau, and return-plateau in-band share, `sm_moves`, max SM step size, and `rate_ref`.
- Flat 90 s hold and three light checks (`Gold`, `Transfer`, `Episode`: CHECK mean, `z_cont`, in-band share).
- Die temp, power, SM clock, empty windows / `[SILENCE]` pairs, `plant=0`, `gap=0`, `integral_on_rail`.
- Your own recommendation on whether any of these switches are ready to graduate to `main` or what still blocks sub-second recovery.

## 5. Guardrails & pushback

- RTX 5080 only, card stays on the riser, stop GPU runs at 83 °C, no display blanking without Ben's written yes.
- Do not force-push or rewrite history, and do not merge to `main` without Ben's explicit go-ahead.
- Push back freely: if unfreezing the integral during slew causes overshoot or ringing, or if a 2 ms window adds more pulse jitter than it saves in phase lag, tell us plainly and propose what you would test next.
