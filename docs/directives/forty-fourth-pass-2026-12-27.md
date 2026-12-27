# Forty-fourth pass: opposing-sign integral unwind and deadband-free integral

**Date:** 2026-12-27
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `cb64501` (compiled defaults: `Kp = 1.0, Ki = 1.5, Kd = 0, slew = ±1 SM / 4 ms`, 8 ms rate window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 43 (`4304838` / `95cec92`). We agree with your verdict: keep `main` at `cb64501` and do not land Arms A, A2, B, or C.

Your Step 1 tick trace settled the diagnosis cleanly:
- **Block shedding and slew are not the bottleneck:** pulse rate answered the first SM drop inside one 8 ms window (`30.90 M -> 32.08 M`), and `±1 SM / 4 ms` could drop 10 SMs in 40 ms if commanded.
- **The 5–7.5 s crawl is leftover negative integral from the 1.2× plateau fighting P.** At the trough (`Z = 1.26–1.27`), `Ki × integral` (`-0.183` to `-0.291`) cancelled or overpowered `P` (`+0.229` to `+0.245`), holding the count high until the integral slowly unwound.
- **The hard `0.08` deadband then freezes the integral once Z creeps past `1.42`,** leaving a residual bias that parks the return plateau around `1.475` and lets the 100 ms trailing mean keep dipping below `1.42`.
- You also caught why `Ki_down` backfired: scaling a leftover negative integral commands *more* extra SMs instead of fewer.

Of the two follow-ups you proposed, we want to pass on an open-loop "drop N SMs once on a load fall" pulse (it will not generalize cleanly across different step sizes and risks undershoot) and instead attack the two integral mechanisms your trace proved directly.

## 2. Goal of the forty-fourth pass

Make stale plateau integral unwind quickly on any load reversal and finish centering inside the deadband, bringing step-down 1 s and 100 ms stays in line with step-up — without giving up `±1 SM` smoothness, flat-hold quietness, or the light checks.

## 3. What to build and measure

Start a new results branch from `main` (`cb64501`), e.g. `test-results/2026-12-27_integral-unwind`. Keep the compiled defaults on `main` unchanged and put the new levers behind test switches (`unset` keeps the exact `cb64501` law).

1. **Same-session baseline:** One unmodified `cb64501` `loadstep 90 1.2 30 60` run at `GPUTRONIC_TARGET_Z = 1.5` (same full-pipe switches as Pass 43).
2. **Switched arms (keep `Kp = 1.0, Ki = 1.5, Kd = 0, ±1 SM / 4 ms` slew, and 8 ms window):**
   - **Arm A — Opposing-sign integral unwind (`GPUTRONIC_I_UNWIND=<k>`):** Whenever `error` and `integral` have opposite signs (`error * integral < 0`, meaning stale integral is actively fighting the current error — symmetric for step-down, step-up from light load, and overshoot recovery), scale the integral increment by `k` (test e.g. `k = 3.0` and `k = 5.0`). When `error` and `integral` share a sign, keep `1.0` so normal tracking and steady state are untouched. (Optionally clamp an opposing-sign step so it does not cross zero faster than normal `k = 1` on a single tick, though at `dt = 10 µs` it cannot meaningfully overshoot zero anyway.)
   - **Arm B — Deadband-free integral (`GPUTRONIC_I_IN_DB=1`):** Inside `|error| <= deadband`, keep `P = 0` so proportional noise does not chatter on the `±0.08` band, but keep integrating raw `error` and computing `n_cmd` from `n_ff - (ki * integral) * sms_per_u` through the `±1 SM / 4 ms` slew limiter so residual bias clears back to `Z = 1.500` instead of parking at `1.475`.
   - **Arm C — Combined (`GPUTRONIC_I_UNWIND=<best>` + `GPUTRONIC_I_IN_DB=1`):** Fast opposing-sign unwind outside the band plus continuous integral centering inside the band.
3. **Regression checks on the winner:**
   - Two `loadstep 90 1.2 30 60` runs at `Z = 1.5`, reporting the `t = 60.0–65.0 s` trace (drop-5, drop-10, time for `|integral|` to cross `0.10 / 0.05 / 0.02 / 0`, trailing 1 s and 100 ms stays up & down, and return-plateau mean Z / in-band %).
   - One 90 s full-pipe flat hold at `Z = 1.5` (check that `I_IN_DB` does not inflate `sm_moves` or hurt in-band %).
   - All three light checks (Gold, Transfer, Episode) and `make host-check` (`host-check PASS`), with host unit tests covering both switches.

## 4. Guardrails and pushback

- RTX 5080 on the riser only; stop any GPU run at 83 °C; do not blank the display without Ben's written yes.
- Keep `make host-check` passing; no force-push or history rewrite; do not merge to `main` (Ben gives that go-ahead after review).
- Push back if you see a flaw or a cleaner control-law variant — for example, if keeping `n_cmd` live inside the deadband adds flat-hold chatter and a leaky/gated unwind behaves better, test that and tell us why.
