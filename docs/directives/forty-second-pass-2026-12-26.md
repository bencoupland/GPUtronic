# Forty-second pass: promote Kp 1.0, Ki 1.5, and ±1 SM / 4 ms slew to compiled defaults

**Date:** 2026-12-26
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `4fe0421`

## 1. Where we stand

Thank you for landing the forty-first pass (`6933750`) and bringing all the live docs up to date (`4fe0421`). `make host-check` passes cleanly on `main`.

Right now `main` still compiles with `Kp = 0.55, Ki = 0.35, Kd = 0` and slew limiting off unless env vars are set. In the forty-first pass (`f0f1c36`), `Kp = 1.0, Ki = 1.5, Kd = 0` with the unfrozen `±1 SM / 4 ms` slew limit on the 8 ms window strictly outperformed `0.55 / 0.35` on every metric that matters:

- **5–10x faster load-step recovery:** trailing 1 s stay `1.00–2.21 s` up / `2.26–2.88 s` down vs `10.51 s` up / `7.56 s` down on `0.55 / 0.35`.
- **Much tighter plateaus:** 1.2 plateau mean `1.495–1.500` (`83.7–83.9%` in band) vs `1.566` (`64.4%`); return plateau `74.0–75.8%` vs `53.6%`.
- **Cleaner actuation:** 100% `±1 SM` steps and fewer total moves (`420–562` per plateau vs `563–940` with up to 5-SM jumps).
- **Solid hold and checks:** 90 s flat hold at `81.3%` in band (`1,410` moves, all `±1 SM`); Gold `93.4%`, Transfer `92.0%`, Episode `86.3%` (all PASS).

We want that to be the out-of-the-box compiled default on `main`, rather than hidden behind test switches.

## 2. Goal of the forty-second pass

Promote `Kp = 1.0, Ki = 1.5, Kd = 0` and `slew = ±1 SM / 4 ms` (with unfrozen integral during transient slew steps) to the compiled defaults on a clean results branch, verify them on the RTX 5080 with **no gain or slew env vars set**, and prepare the branch for Ben's landing go-ahead onto `main`.

## 3. What to change and test

Start a new results branch from `main` (`4fe0421`), e.g. `test-results/2026-12-26_promote-slew-defaults`.

1. **Compiled defaults:**
   - Set `GPUTRONIC_GOLD_KP = 1.0f`, `GPUTRONIC_GOLD_KI = 1.5f`, `GPUTRONIC_GOLD_KD = 0.0f` in `include/gputronic.h`.
   - Make `slew_sms = 1` and `slew_s = 0.004f` (`±1 SM / 4 ms`) the compiled default in `src/gputronic_gold.cu` (and header default macros if appropriate).
   - Keep `GPUTRONIC_KP`, `GPUTRONIC_KI`, `GPUTRONIC_KD`, `GPUTRONIC_SLEW_SMS`, and `GPUTRONIC_SLEW_MS` working as overrides — and make sure setting `GPUTRONIC_SLEW_SMS=0` (or `GPUTRONIC_SLEW_MS=0`) cleanly disables the slew limiter for A/B tests.
   - Keep the hard `0.08` deadband, `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC = 0.20f` (16.4 SMs of 82), `GPUTRONIC_RATE_WIN_US = 8000`, 82-block launch, floor 2, and `GPUTRONIC_SMOOTH_DB` off by default.
2. **Host tests & live docs:**
   - Keep `tests/test_gputronic_law.c` green (updating any default-value expectations if needed) and verify `make host-check` prints `host-check PASS`.
   - Update `README.md`, `STATUS.md`, `ROADMAP.md`, `GROK_BOT.md`, `docs/GPUtronic-GOLD-1.0-FUNCTION-FRAME.md`, and CLI usage text on the results branch so the documented defaults match the new compiled binary.
3. **Hardware verification (pure compiled defaults — NO `GPUTRONIC_KP/KI/KD` or `GPUTRONIC_SLEW_*` env vars set):**
   - Two back-to-back full-pipe load steps (`loadstep 90 1.2 30 60`, `GPUTRONIC_TARGET_Z = 1.5`, same full-pipe plant switches as pass 41).
   - One 90 s flat full-pipe hold at `Z = 1.5`.
   - All three light checks (`Gold`, `Transfer`, `Episode`).
   - Confirm from startup logs that the compiled defaults (`Kp 1.0, Ki 1.5, Kd 0, slew 1 SM / 4 ms, 8 ms window`) are actually active with those env vars unset.

## 4. What to report

Write a concise verification report under `docs/analysis/` on the results branch with:
- Confirmation of compiled defaults active with env vars unset and `host-check PASS`.
- Both load-step runs (trailing 1 s and 100 ms stays up/down, peak/trough Z, plateau means and in-band %, `sm_moves`, max SM step, `rate_ref`).
- 90 s flat hold and all three light checks (CHECK mean, `z_cont`, in-band %).
- Die temp, power, SM clock, `[SILENCE]` pairs, `plant=0`, `gap=0`, `integral_on_rail=0`.

## 5. Guardrails & pushback

- RTX 5080 only, card stays on the riser, stop GPU runs at 83 °C, no display blanking without Ben's written yes.
- Do not force-push or rewrite history, and do not merge to `main` yet — Ben will give the merge go-ahead after we review the verification run.
- Push back freely if anything unexpected shows up under the new defaults or if you see a cleaner way to wire the `GPUTRONIC_SLEW_SMS=0` disable switch.
