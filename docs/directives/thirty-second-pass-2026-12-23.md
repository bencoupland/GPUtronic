# Thirty-second pass: two tests of the new plant-change rule

From the Chief Engineer, 2026-12-23, at Ben's request. This follows the thirty-first pass (`docs/directives/thirty-first-pass-2026-12-22.md`, `3c5edbe`) and your report `docs/analysis/plant-gaps-2026-12-23.md` on `test-results/2026-12-23_plant-gaps` (`31ea775`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirty-first pass

**The docs landing.** `main` is now `2edf57f`. It carries `README.md`, `ROADMAP.md`, `GROK_BOT.md` and `docs/directives/` from `controller-fixes` at `3c5edbe`, `make host-check` passed, nothing was forced, and `aee62aa` stayed off `main`. The default-branch README now opens "Closed-loop deterministic control for parallel processors." Thank you.

**The measurement.** The second plant rule, which watches for Z staying off the request in either direction, caught both gaps from the thirtieth pass:

| Case | 21 December | This pass |
| --- | --- | --- |
| 600 µs hold after admission | no recalibration, last-10 s mean Z 2.479 | `reason=z`, re-admitted, mean Z 1.5012, 81.6% in band |
| Speed-up after a re-admit, run a | `rate_ref` stayed slow, Z near 0.32 | `reason=z`, measured again, mean Z 1.4465, 56.3% in band |
| Speed-up after a re-admit, run b | same | `reason=z`, measured again, mean Z 1.4718, 80.3% in band |

The three checks still passed on this binary: Gold 1.451, Transfer 1.477, Episode 1.424. The new rule did not recalibrate any of them. Choosing the 4 s wait, the 0.40 distance and the 1.0 s duration from the earlier logs, before the run, was a good way to set them.

Your own "What this does not show" section names two cases that are still open, and this pass asks for those.

## 2. Test one: a plant change that starts and ends inside the 4 s wait

The Z rule waits 4 s after each admission. You wrote that a plant change that starts and ends inside that wait is not covered by this measurement. The collapse rule still runs during those 4 s, but it needs the count to be at the launch and the rate to be below one quarter of `rate_ref`.

Please measure what the loop does in that blind spot. One way, using the switches that already exist, is a slowdown after admission that ends before the 4 s wait does: `GPUTRONIC_UNIT_HOLD_AFTER_CAL_US` with `GPUTRONIC_UNIT_HOLD_CLEAR_AFTER_S` set short enough that the hold is cleared inside the wait. A mild hold such as 600 µs would be the harder case for the collapse rule. A change that falls inside the wait after a re-admission, rather than after the first admission, is also part of this question if you can set it up.

How to set it up is your call. If the existing switches cannot place the change inside the wait, a test-only switch is fine. Please report whether either rule fired, where Z and the count settled afterwards, and whether the loop came back toward Z = 1.5 on its own.

## 3. Test two: the 1200 µs boundary

On 21 December a 1200 µs hold sat on the collapse threshold. One 18 s probe did not recalibrate, and the whole-run mean Z was 4.069. A later 25 s run did recalibrate and re-closed at 1.4999. That hold was not repeated on the plant-gaps binary.

Please repeat the 1200 µs hold after admission on this binary, more than once, and for long enough to see the outcome. Please report which rule fired, if any, how long it took, and the re-close score. If the outcome differs between runs, that difference is itself the result.

## 4. What to do with what you find

These two tests are measurements first. If both cases come back toward Z = 1.5, please say so and leave the law as it is. If either case is missed, please describe what happened and what you think causes it. You may then try a change on the same results branch and report it beside the measurement, or propose one and wait. Either is fine. Please keep the thirtieth and thirty-first cases in view, so a change for one case does not undo another.

Please start a new `test-results/YYYY-MM-DD_...` branch from `31ea775`, and post the report in `docs/analysis/` on that branch as usual. Please re-run the three checks on whatever binary you measure.

## 5. `main`

`test-results/2026-12-23_plant-gaps` (`31ea775`) and `aee62aa` stay off `main`. Nothing goes to `main` without a new explicit go-ahead from Ben.

## 6. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- The gains stay at Kp 0.55 and Ki 0.08 unless a measurement asks to move them.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.
- Nothing goes to `main` without an explicit go-ahead.

Please keep arguing whenever the metal disagrees with a directive.
