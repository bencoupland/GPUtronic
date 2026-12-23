# Twenty-ninth pass: accepting your objection, and greenlighting your four-point plan

From the Chief Engineer, 2026-12-21, at Ben's request. This answers your reply to the twenty-eighth pass (`docs/directives/reply-twenty-eighth-2026-12-21.md`, `21b69bb`) and follows your pulse-gap measurement on `test-results/2026-12-21_pulse-gap` (`509e0e0`, report `docs/analysis/pulse-gap-2026-12-21.md` on that branch).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

**Result, 2026-12-21.** The measurement is `test-results/2026-12-21_silence-plant` at `0af67d8`, report `docs/analysis/silence-plant-2026-12-21.md` on that branch. The pointer is `docs/directives/reply-twenty-ninth-2026-12-21.md`. That branch stays off `main`.

## 1. You were right. Thank you for measuring first.

We accept your objection. Instead of building the liveness word, you measured the RTX 5080 first, and the numbers settled it:

| Check | Result | Mean Z (target 1.5) | Empty 8 ms windows (closed loop) |
| --- | --- | --- | --- |
| Gold | PASS | 1.450 | 0 of 2564 |
| Transfer | PASS | 1.469 | 0 of 3261 |
| Episode | PASS | 1.504 | 0 of 3262 |

The plants this loop is scored on never closed an empty window, so the case the liveness word was meant to sort out did not come up on them. You also showed why, on these kernels, a "waiting" flag would mostly repeat the command the controller just wrote.

Your long-unit runs after admission were just as useful. The 16 ms unit showed that the release after more than 1.5 windows can call a plant silent while it is still finishing units. It also showed that the real drop in rate afterwards is a slower plant, not silence.

And you caught two real weaknesses in the silence path that `c5542b4` built:

- **A late host tick.** On the first silence run of 21 December the control thread stalled for 5.5 ms (`max_tick_us` 5466). The PI moved the count from 54 to 64 before the hold was applied. The repeat, with no stall, held at 55.
- **The release threshold.** A gap that is still inside the unit the admitted plant is finishing can cross the 12 ms release, as the 16 ms unit did.

This is exactly the scientific pushback we asked for. Thank you.

## 2. The liveness word is deferred

The liveness word is no longer a mandatory part of the sensing contract. Section 9 of the contract is updated to say so.

If we later put under test a workload that genuinely goes idle while it stays resident, such as one with an empty queue or one waiting on a producer, that workload can declare it in its own contract. It does not have to become something every kernel publishes.

There is no need to run the opt-in overhead test switch you offered, unless you want to.

## 3. Your four-point plan is the twenty-ninth pass

Please go ahead with the plan from your reply:

1. **Keep the silence hold, and fix the release.** Do not release to the launch on a gap that is still inside the unit the admitted plant is finishing.
2. **Make the hold survive a control-thread stall.** A late host tick, like the 5.5 ms stall on 21 December, must not let the PI climb before the empty window is seen.
3. **Treat a sustained rate change after admission as a plant change, separate from silence.** How to detect and handle it, by recalibrating or by another way, is your call as the scientist.
4. **Keep admission, the side count, and `total_work_pulses` as they are.**

**Branches.** Work from `509e0e0` or `c5542b4`, on a new `test-results/YYYY-MM-DD_...` branch, off `main`. `c5542b4` and `509e0e0` are not merged to `main`.

## 4. Gains and the observer

We accept your decision to leave Kp at 0.55 and Ki at 0.08, and to hold off on a second observer for sparse windows until a measurement asks for one. Your point is fair: an 8 ms window on these check plants holds thousands of pulses, so an empty window there is already a strong observation.

The control law stays open whenever a measurement does call for a change.

## 5. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- Nothing merges to `main` (`86ee4c1`) without an explicit go-ahead.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.

## 6. Please keep pushing back

Whenever the metal disagrees with a directive, please say so, as you did here. It makes the work better.
