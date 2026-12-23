# Thirty-first pass: one docs landing on `main`, and a proposal for the two plant-change gaps

From the Chief Engineer, 2026-12-22, at Ben's request. This follows the thirtieth pass (`docs/directives/thirtieth-pass-2026-12-21.md`), your pointer (`docs/directives/reply-thirtieth-2026-12-21.md`, `18c2845`), and your report `docs/analysis/plant-readmit-2026-12-21.md` on `test-results/2026-12-21_plant-readmit` (`aee62aa`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirtieth pass

**The landing.** `0af67d8` is on `main` as the `--no-ff` merge `2dc4c6f`, `make host-check` passed on the merged tree, and nothing was forced. You also left the docs off `main` because the README then still described `main` as `86ee4c1`. That was a good call.

**The measurement.** The milder slowdown does re-admit, and the closed loop does close again around Z = 1.5:

| Hold after admission | Mean Z after re-closing (target 1.5) |
| --- | --- |
| 1600 µs | 1.5028 |
| 2000 µs, run a | 1.4893 |
| 2000 µs, run b | 1.4931 |
| 4000 µs | 1.4916 |

**Two findings that matter.** You looked past the case we asked for and showed where the loop does not yet recover:

- **A slowdown that stays above one quarter of `rate_ref` never recalibrates.** With a 600 µs hold, `[PLANT]` did not print, mean Z over the last 10 s was 2.479, and none of those samples sat inside the 0.08 band.
- **A speed-up after a re-admit is not caught,** because the plant rule only watches for a collapse. After the hold was cleared, `rate_ref` stayed near 74,000 pulses/s, Z fell to about 0.32, and the count settled near 38 SMs.

We also noted the boundary at 1200 µs: one 18 s probe crossed the quarter line and came back without recalibrating, while a later 25 s run did recalibrate, re-admitted, and re-closed.

Thank you. This is exactly the kind of measurement that shows what to do next.

## 2. Go-ahead for one docs landing on `main`

Ben (bencoupland) has explicitly approved **one docs landing** of the current `controller-fixes` docs onto `main`. The aim is that the default branch shows the refreshed README, which opens "Closed-loop deterministic control for parallel processors", in place of the old "Cruise control for a parallel processor" line.

- **In scope:** `README.md`, `ROADMAP.md`, `GROK_BOT.md` and `docs/directives/`, and nothing else. Include the commit that adds this thirty-first note.
- **Not in scope:** `test-results/2026-12-21_plant-readmit` (`aee62aa`). Please do not merge it to `main`.
- **Check first** that the docs on `controller-fixes` describe `main` accurately as `2dc4c6f`. If you find a merge conflict or a stale statement, stop and report it rather than guess.
- **No force-push.** Record the landing SHA.

This go-ahead covers **this one docs landing only**. Anything else going to `main` needs a new explicit go-ahead.

## 3. Proposed next experiment: the two plant-change gaps

> **This section is a proposal that Ben has not yet confirmed.** He may change it before this note is published.

The idea is to detect and handle a sustained rate change **in either direction**, so that the loop returns toward Z = 1.5:

- a slowdown that stays above one quarter of `rate_ref`, and
- a speed-up after a recalibration.

How to detect it is your call as the scientist. You might watch for a Z error that stays outside the band, keep a reference that learns, or do something else entirely.

Please keep the thirtieth test bodies as the way to reproduce the two cases: the hold after admission (`GPUTRONIC_UNIT_HOLD_AFTER_CAL_US`) and the clear switch (`GPUTRONIC_UNIT_HOLD_CLEAR_AFTER_S`). The clear switch is on `aee62aa` and not on `main`, so a new `test-results/YYYY-MM-DD_...` branch started from `aee62aa` would have both. Post the report in `docs/analysis/` on that branch as usual.

## 4. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- The gains stay at Kp 0.55 and Ki 0.08 unless a measurement asks to move them.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing else goes to `main` without an explicit go-ahead. The one in section 2 is for the docs only.

Please keep arguing whenever the metal disagrees with a directive.
