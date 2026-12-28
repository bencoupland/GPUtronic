# Forty-fifth pass: confirm opposing-sign integral unwind (k = 3) and threshold gating

**Date:** 2026-12-28
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `cb64501` (compiled defaults: `Kp = 1.0, Ki = 1.5, Kd = 0, slew = ±1 SM / 4 ms`, 8 ms rate window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 44 (`8c7419f` / `cbc8a62`). That was a clean, decisive pass:
- **Opposing-sign integral unwind at `k = 3.0` (`I_IN_DB` off) solved the step-down crawl** on both clean runs (slow plant `40.5 M` compare and fast plant `46.6 M` `load-b`): 1 s down stay dropped from `3.31–3.71 s` to **`1.000 s`**, 100 ms down stay dropped from `11.41–13.92 s` to **`2.46–2.63 s`**, every scored step stayed `±1 SM`, and same-session flat holds matched (`71.8%` vs `71.9%`).
- **`k = 5.0` and `I_IN_DB=1` (alone or combined) are ruled out:** `k = 5` eroded plateau integral during ordinary hunting and parked the return plateau low (`1.448`), while `I_IN_DB=1` raised SM moves (`3,728–4,519`) without fixing the crawl.
- **We agree not to merge `8c7419f` yet** because `load-a` was contaminated by a 50.2 ms stall/clock dip (`1,552 MHz`) and silence release to 82 SMs before `t = 60` (leaving only one clean regression repeat), and Gold CHECK mean dipped to `1.444` alongside a plant free-run shift (`490 k -> 547 k`).

## 2. Goal of the forty-fifth pass

Confirm `k = 3.0` on two clean back-to-back repeats at one plant rate, test whether gating unwind by error magnitude (`|error| >= 2 × deadband`, i.e. `0.16`) eliminates ordinary-hunting plateau erosion and any Gold CHECK bias while keeping the `1.000 s` step-down stay, and fix the `GAP` line printing `silence=0` after a silence release.

## 3. What to build and measure

Start a new results branch from `main` (`cb64501`), e.g. `test-results/2026-12-28_confirm-unwind`. Drop `I_IN_DB` and `k = 5`. Keep compiled defaults on `main` unchanged (switches default off until Ben approves landing).

1. **Test switches:**
   - Carry forward `GPUTRONIC_I_UNWIND=<k>` (opposing-sign integral scale with the same zero-crossing clamp from Pass 44).
   - Add `GPUTRONIC_I_UNWIND_ERR=<e>` (optional float, default `0.0` = ungated): when `> 0`, apply `i_unwind` only while `error * integral < 0` **and** `fabsf(error) >= i_unwind_err` (test `0.16`, i.e. `2 × deadband`, so normal hunting right outside `0.08` never erodes plateau integral or nudges Gold).
   - Fix the minor `GAP` telemetry bug caught on Pass 44 `load-a` where `silence=0` was printed even after a silence release to 82 SMs.
   - Add host unit tests covering `i_unwind_err` gating and keep `make host-check` passing (`host-check PASS`).
2. **Back-to-back full-pipe confirmation (same session, watch `rate_ref` stability):**
   - One unmodified `cb64501` `loadstep 90 1.2 30 60` baseline at `GPUTRONIC_TARGET_Z = 1.5` (same full-pipe switches as Pass 44).
   - **Arm 1 — Ungated `k = 3.0` (`GPUTRONIC_I_UNWIND=3.0`):** two clean `loadstep 90 1.2 30 60` runs (if a run hits a silence release or >20 ms stall, note it and run one clean replacement so we have two uncontaminated repeats).
   - **Arm 2 — Threshold-gated `k = 3.0` (`GPUTRONIC_I_UNWIND=3.0 GPUTRONIC_I_UNWIND_ERR=0.16`):** two clean `loadstep 90 1.2 30 60` runs.
   - Report the same `t = 60.0–65.0 s` unwind table (drop-5, drop-10, `|integral|` crossings, 1 s & 100 ms stays up/down, 1.2 plateau integral at `t = 60`, return plateau mean Z / in-band %, `sm_moves`, max step).
3. **Winner flat hold & back-to-back light checks:**
   - Pick the cleaner winner between Arm 1 and Arm 2.
   - Run one 90 s full-pipe flat hold at `Z = 1.5`.
   - Run **back-to-back** Gold checks (`unset` vs winner) at the same plant rate, plus Transfer and Episode checks on the winner, to verify there is no Gold CHECK mean bias.
   - Run `make host-check` (`host-check PASS`) and give a clear recommendation on whether the winner is ready to promote to compiled default on `main`.

## 4. Guardrails and pushback

- RTX 5080 on the riser only; stop any GPU run at 83 °C; do not blank the display without Ben's written yes.
- No force-push or history rewrite; do not merge to `main` (Ben gives that go-ahead after review).
- Push back if you see a cleaner gate (e.g. `0.12` vs `0.16`, or a different check) and explain why.
