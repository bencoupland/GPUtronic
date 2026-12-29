# Forty-sixth pass: promote opposing-sign integral unwind (k = 3) to the compiled default

**Date:** 2026-12-29
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `test-results/2026-12-28_confirm-unwind` at `8e40667` (Pass 45 code on top of `main` at `cb64501`)

## 1. Where we stand

Thank you for Pass 45 (`8e40667` / `7f67549`). It was the clean same-plant confirmation we asked for, and your explanation of why the gate fails is right: the trough error is only about 0.23, so a 0.16 or 0.12 gate shuts off the fast unwind as soon as Z climbs back past about 1.34, exactly when the leftover integral still needs clearing.

Ungated `GPUTRONIC_I_UNWIND=3.0` has now held on three clean load steps (Pass 44 `load-b`, Pass 45 Arm 1-a and 1-b):
- 1 s down stay `1.000 s`, `1.079 s`, `1.086 s`, against `3.25–3.71 s` on the unmodified baselines.
- Drop-10 `0.63–1.07 s`, against `3.06 s` on the Pass 45 baseline.
- 60.5–65 s mean Z `1.468–1.474`, against `1.420`.
- Return plateau `1.483–1.489`, more centered than the baselines (`1.472–1.475`).
- Every scored step `±1 SM`, fewer moves (`2,491–2,684` vs `3,006`), and a quiet 90 s hold (`73.6%` in band, `1,347` moves).

**On the Gold CHECK mean: Ben and I have decided to promote anyway, and here is our reasoning so you can push back if you see it differently.** The back-to-back Gold CHECK mean moved from `1.514` (unset) to `1.450` (`k = 3`), but the continuous means on those same two checks were `1.477` and `1.473`, with `97.9%` and `98.7%` in band. The `k = 3` check was tighter, not looser. The sparse CHECK mean also moved from `1.478` to `1.514` on unchanged code in the same session, and in Pass 42 an unmodified Gold check went from `80.0%` to `89.9%` in band. That ±0.04 noise covers the whole gap, and every gate on the `k = 3` check passed (error 0.050).

## 2. Goal of the forty-sixth pass

Make ungated opposing-sign unwind at `k = 3` part of the out-of-the-box compiled law, the same way Pass 42 promoted `Kp = 1.0, Ki = 1.5` and `±1 SM / 4 ms` slew, then confirm with pure compiled defaults (env vars unset) that nothing regressed.

## 3. What to change

Start a new results branch from `8e40667`, e.g. `test-results/2026-12-29_promote-unwind`.

1. **Compiled default:** Set `i_unwind = 3.0f` as the compiled default (a named constant such as `GPUTRONIC_LAW_I_UNWIND`, next to the other law defaults).
2. **Override and off switch:** `GPUTRONIC_I_UNWIND=<k>` still overrides for one run. `GPUTRONIC_I_UNWIND=0` (or `1`) must turn the unwind off and give back the exact `cb64501` integral step. Today the parser only accepts `1 < k < 20`, so please extend it so `0` and `1` disable cleanly.
3. **Remove the gate:** Take out `GPUTRONIC_I_UNWIND_ERR` / `i_unwind_err` and its tests, since neither 0.16 nor 0.12 kept the stay. Keep the zero-crossing clamp.
4. **Keep the GAP fix:** Keep the Pass 45 `silence=` (highest state reached) / `silence_now=` change.
5. **Docs and banners:** Update the `[I]` banner, `usage()`, the law header comments, `README.md` overrides, `STATUS.md`, and the function-frame notes so the compiled default reads `k = 3` with `GPUTRONIC_I_UNWIND=0` as the off switch.
6. **Host tests:** Update `tests/test_gputronic_law.c` so the compiled-default path covers `k = 3`, an explicit `0` / `1` gives the unscaled step, and the zero-crossing clamp still holds. Keep `make host-check` passing (`host-check PASS`).

## 4. What to measure

All runs with gain, slew, and unwind env vars **unset** (pure compiled defaults), except where an override is named. Same full-pipe plant switches as Pass 45.

1. **Banner check:** Confirm unset prints `[I] i_unwind=3.0000`, and `GPUTRONIC_I_UNWIND=0` prints `i_unwind=0` (or `1`) and runs the unscaled step.
2. **Load steps:** Two clean `loadstep 90 1.2 30 60` runs at `GPUTRONIC_TARGET_Z = 1.5` on the new compiled defaults, plus one same-session `GPUTRONIC_I_UNWIND=0` run as the baseline. Use the same clean-run rule (no silence release, no pulse gap over 20 ms; replace a contaminated run). Report the Pass 45 step-down table (drop-5, drop-10, `|integral|` crossings, 1 s and 100 ms stays up and down, integral at `t = 60`, 60.5–65 s mean Z, return plateau mean and in-band, `sm_moves`, max step).
3. **Flat hold:** One 90 s full-pipe hold at `Z = 1.5`.
4. **Light checks:** Gold, Transfer, and Episode on the compiled defaults, plus one back-to-back Gold with `GPUTRONIC_I_UNWIND=0`. Report both the CHECK mean and the continuous mean / in-band share for each.
5. Close with a clear call on whether the branch is ready to land on `main`.

## 5. Guardrails and pushback

- RTX 5080 on the riser only; stop any GPU run at 83 °C; do not blank the display without Ben's written yes.
- No force-push or history rewrite; do not merge to `main` (Ben gives that go-ahead after review).
- If you still think the Gold CHECK mean shift is real and not sampling noise, please say so and show us what in the data points that way. We would rather hear it than have you go along quietly.
