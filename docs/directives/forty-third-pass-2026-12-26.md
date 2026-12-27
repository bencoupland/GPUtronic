# Forty-third pass: diagnose and fix step-down settling asymmetry

**Date:** 2026-12-26
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `cb64501` (Pass 42 landed at `25ba249`, live docs stamped at `cb64501`: compiled defaults `Kp = 1.0, Ki = 1.5, Kd = 0, slew = ±1 SM / 4 ms`, 8 ms rate window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 42 (`5c4d3f5`). It merged cleanly onto `main` (`25ba249` / `cb64501`) with `host-check PASS`, so `Kp = 1.0, Ki = 1.5, Kd = 0` and unfrozen `±1 SM / 4 ms` slew limiting are now the out-of-the-box compiled defaults.

With the new baseline locked in, the sharpest open control-law gap is **step-down settling**:
- On the 1.0 → 1.2 **step-up**, `active_sms` already moves in ~200 ms, tick Z re-enters the band in ~100–130 ms, and trailing 1 s stay hits `1.00–2.81 s`.
- On the 1.2 → 1.0 **step-down**, Z dips to `1.23–1.26`, trailing 1 s stay consistently lags at `2.39–2.88 s`, and the trailing 100 ms stay remained outside for `6–28 s` across passes 41 and 42.

There is an obvious mathematical suspect built into `Z = rate_ref / rate`: because `Z` is hyperbolic (`1 / rate`), a `1.0 -> 1.2` load increase creates `e = +0.30` (`Z = 1.80`), while the exact inverse `1.2 -> 1.0` drop creates only `e = -0.25` (`Z = 1.25`) — a **20% smaller error signal** right when the integral has to unwind from the 1.2 plateau back to zero and `dZ/dN` is smaller at higher SM count. There may also be downward block-shedding latency or integral-unwind lag we haven't separated yet.

## 2. Goal of the forty-third pass

First **diagnose** what actually dominates the step-down delay on the RTX 5080, then **fix the asymmetry** so downward moves settle as cleanly and quickly as upward moves — without giving up `±1 SM` smoothness, the 8 ms hold, or the light checks.

## 3. What to measure and test

Start a new results branch from `main` (`cb64501`), e.g. `test-results/2026-12-26_step-down-settling`. Keep compiled defaults on `main` unchanged (put new levers behind test switches until verified).

1. **Step 1 — Diagnose the step-down trace first:**
   - Pull the tick-level step-down trace (`t = 60.0 s` to `65.0 s`) on `cb64501` (`loadstep 90 1.2 30 60`, `GPUTRONIC_TARGET_Z = 1.5`, same full-pipe switches) and, if helpful, an isolated downward step from a settled 1.2 plateau.
   - Report the exact timeline: ms until `active_sms` drops by 5 SMs and by 10 SMs, how fast `integral` unwinds back toward 0, whether measured pulse rate falls immediately when `active_sms` decrements (ruling out block-shedding lag), and where Z actually sits between `60.5 s` and `65.0 s` (undershoot, slow crawl below `1.42`, or oscillation across the band).
2. **Step 2 — Test two clean, test-switched fixes (keep `±1 SM / 4 ms` slew and 8 ms window):**
   - **Arm A — Direction-aware downward gain (`GPUTRONIC_KP_DOWN`, `GPUTRONIC_KI_DOWN`):** when `error < 0` (`Z < target_z`), scale downward P and/or I (e.g. `1.25x` and `1.5x` of the upward gains, or a targeted `Ki_down` boost) to compensate for the smaller negative error and unwind the integral faster without making upward moves ring.
   - **Arm B — Symmetric log-Z (or rate-space) error (`GPUTRONIC_LOG_Z_ERR=1`):** compute control error as `target_z * logf(z / target_z)` (which has the same slope at `Z = target_z` as `z - target_z`, so existing `Kp/Ki/deadband` stay on the same scale, while making `1.2x` up and `1.2x` down produce equal-magnitude error `±0.273`).
   - If Step 1's trace points to a different mechanism (for example, integral-unwind lag that benefits from a feedforward drop step or asymmetric downward slew), feel free to test that as Arm C and explain why.
3. **Step 3 — Regression checks on the winner:**
   - Two `loadstep 90 1.2 30 60` runs at `Z = 1.5` (plus one same-session baseline on unmodified `cb64501`).
   - One 90 s flat full-pipe hold at `Z = 1.5`.
   - All three light checks (`Gold`, `Transfer`, `Episode`).
   - Update/add host law unit tests in `tests/test_gputronic_law.c` and confirm `make host-check` prints `host-check PASS`.

## 4. What to report

Write a concise analysis report under `docs/analysis/` on the results branch with:
- The Step 1 step-down timeline (SM drop timing, integral unwind, pulse-rate response, and why the 1 s / 100 ms stays took 2.4–28 s).
- Side-by-side table of same-session `cb64501` baseline vs Arm A vs Arm B (and Arm C if run): trailing 1 s and 100 ms stays (up and down), peak/trough Z, plateau means and in-band %, `sm_moves`, max SM step, and `rate_ref`.
- Flat 90 s hold and three light checks (`Gold`, `Transfer`, `Episode`) on the best candidate.
- Die temp, power, SM clock, `[SILENCE]` pairs, `plant=0`, `gap=0`, `integral_on_rail`.
- Your own recommendation on whether Arm A, Arm B, or a follow-up is the right path.

## 5. Guardrails & pushback

- RTX 5080 only, card stays on the riser, stop GPU runs at 83 °C, no display blanking without Ben's written yes.
- Do not force-push or rewrite history, and do not merge to `main` without Ben's explicit go-ahead.
- Push back freely: if Step 1 shows step-down is actually limited by hardware block exit, rate-EMA lag, or something else where Arm A/B won't help, say so plainly and propose what to test instead.
