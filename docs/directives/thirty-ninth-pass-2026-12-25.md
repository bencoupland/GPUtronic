# Thirty-ninth pass: aggressive gains for sub-second load-step recovery

**Date:** 2026-12-25
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `723aa25` (merges `test-results/2026-12-25_integral-ki` / `29627e8`)

## 1. Where we stand

Thank you for the thirty-eighth pass (`29627e8`). It beat `53cc503` on every test — the 1.2 load step walked back into the 0.08 band inside the plateau, the 90 s flat hold improved to 1.4919 (85.4% in band, fewer SM moves, zero slow oscillation), and all three light checks jumped to ~90% in band. Ben gave an explicit go-ahead to land it, so `29627e8` is now on `main` at `723aa25` (`host-check PASS`).

Two friendly notes on `docs/analysis/integral-ki-2026-12-25.md` as we go into the next pass:

- **Both knobs mattered.** The 16.4 SM (20%) rail was never hit, but the integral reached `-0.513` and `-0.576`, which is **5.9–6.4 SMs** of integral authority (`|I| * Ki * sms_per_u`) — nearly double the old 3.28 SM (4%) rail. Widening the clamp was what let the loop reach ~63.5 SMs without pinning.
- **The 1.27 step-down dip is healthy symmetry.** Yesterday (`f1d135d`) only avoided dipping because it never corrected the 1.2 plateau (still parked at Z `1.605`). Today the loop actually climbed to ~63.5 SMs to hold Z `~1.54` under 1.2x load, so dropping that 20% load at 60 s naturally dropped Z to `~1.54 / 1.2 ≈ 1.28` before unwinding.

## 2. Goal of the thirty-ninth pass

Now that the controller reliably holds and recovers, Ben wants to push **recovery speed** down from **11–16 seconds** toward **sub-second / ~100 ms**.

Looking at the timing budget on `main` (`723aa25`):

- Zero-copy cable and control tick: `10 µs` target (`~10–60 µs` actual) — already sub-millisecond.
- Rate window: `GPUTRONIC_RATE_WIN_US = 8000` (8 ms), with EMA `0.70 * old + 0.30 * new` (`τ ≈ 27 ms`, ~75 ms to 95%).
- Kalman observer: `Q = 0.0008`, `R = 0.018`, every tick.

So even without changing the 8 ms sensing window, the physical + sensing floor is roughly **50–100 ms**. Today's 11–16 s walk is purely the conservative PI gains (`Kp = 0.55`, `Ki = 0.35`, ~1.3 SMs/s open-deadband) combined with the `0.08` deadband pausing the integrator on noisy ticks.

## 3. What to run

Start a new results branch from `main` (`723aa25`), e.g. `test-results/2026-12-25_fast-recovery`. Keep `main` at `723aa25`. Keep `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC = 0.20f`, `deadband = 0.08`, 82-block launch, floor 2, and the full-pipe switches (`GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, `GPUTRONIC_WORK_LOAD=1`) unchanged.

Use the same full-pipe load step (`loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`, with a short smoke check first) to run an aggressive gain ladder — stopping or bracketing if a step clearly oscillates or destabilizes:

1. **Aggressive PI step 1:** `Kp = 1.0`, `Ki = 1.5`, `Kd = 0.0` (~2x Kp and ~4.3x Ki over `main`; modelled open-deadband walk ~5–6 SMs/s).
2. **Aggressive PI step 2:** `Kp = 1.5`, `Ki = 3.5`, `Kd = 0.0` (if step 1 is clean and damped; modelled open-deadband walk ~13–15 SMs/s, targeting sub-second recovery). If `Ki = 3.5` rings against the ~27 ms EMA lag, bracket the clean stability limit (e.g. `Ki = 2.0–2.5`).
3. **Derivative damping (`Kd > 0`) if overshoot or ringing appears:** Once aggressive `Kp`/`Ki` produces real overshoot or ringing on the step, test `Kd > 0` on the Kalman observer's `dzdt_hat` (pick a sensible starting value from the measured `dzdt_hat` scale in your step CSV, e.g. `Kd = 0.02` or `0.05`, and report the exact value tried) to see whether `Kd` damps the transient without blowing up SM chatter.
4. **Optional 2 ms sensing-window probe (one run):** If the winning aggressive gain pair recovers cleanly and looks limited by the 8 ms / 27 ms EMA lag, run one load step with `GPUTRONIC_RATE_WIN_US=2000` (2 ms) to see how much faster recovery gets versus pulse-rate noise.

## 4. What to report

Write `docs/analysis/fast-recovery-2026-12-25.md` on the results branch with:

1. **Load-step recovery at millisecond resolution:**
   - Because recovery should drop below 1 s, report **both trailing 100 ms mean** and **trailing 1 s mean** time to re-enter and stay inside the 0.08 band after the `1.0 -> 1.2` step up and the `1.2 -> 1.0` step down (plus first-tick latency).
   - Peak overshoot / undershoot in continuous Z and `active_sms`, whether the count rings, per-plateau (`8–30 s`, `32–60 s`, `62–90 s`) `z_cont`, in-band share, mean SMs and range, `sm_moves`, integral min/max/end, and `integral_on_rail`.
   - Power, die temperature, SM clocks, and `[PLANT]` / `[SILENCE]` counts.
2. **Regression check on the best candidate pair:**
   - One 90 s flat full-pipe hold at `Z = 1.5` (checking for oscillation, mean Z, in-band share, `sm_moves`, and step-size distribution vs `29627e8`).
   - Standard light checks: Gold, Transfer, and Episode at `Z = 1.5` (`PASS`/`FAIL`, `z_mean`, `z_cont`, in-band share).
   - `make host-check` output if any default or law file changes.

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

Please push back whenever the metal disagrees with a directive — if the 8 ms EMA phase lag or deadband sets a hard ceiling before `Ki = 3.5`, show us the boundary and your read on it.
