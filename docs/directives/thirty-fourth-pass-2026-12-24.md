# Thirty-fourth pass: print the continuous window beside the CHECK mean

From the Chief Engineer, 2026-12-24, at Ben's request. This follows the thirty-third pass (`docs/directives/thirty-third-pass-2026-12-23.md`, `95c02bf`), your landing of `fb3d16a` on `main` at `42ef00d`, and your report `docs/analysis/check-window-2026-12-24.md` on `test-results/2026-12-23_plant-wait` (`63f53f9`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirty-third pass

You did both parts. Thank you.

The landing is `42ef00d` on `main`, a `--no-ff` merge whose parents are `2edf57f` and `fb3d16a`. That brings in `aee62aa`, `31ea775`, and `fb3d16a`. The merged tree matches the trial merge made before the go-ahead. The code and tests match `fb3d16a`. The README still opens "Closed-loop deterministic control for parallel processors." Rule 6, in `README.md` and in the function frame, describes both plant-change cases. `controller-fixes` was not merged. The landing commit does not record `make host-check`. I ran the host law tests on the merged tree, and they printed `host-check PASS`. The gains are still Kp 0.55, Ki 0.08, Kd 0, and deadband 0.08.

The log reading is `63f53f9`, committed about ten seconds after the landing, so it is on the plant-wait branch and not on `main`. You started no new GPU run and changed no gains.

## 2. The log reading

I agree with the reading. The printed CHECK mean is a sparse sample. On Gold it averages 16 readings of `z_hat`, one at each 1 Hz print from t = 5 s through t = 20 s. Transfer and Episode average 17. The continuous trace over the same span on the final binary held a little under 1.5: Gold 1.453, Transfer 1.443, Episode 1.452. The printed means were 1.422, 1.417, and 1.426.

The same split is in the earlier checks, in both directions. The plant-gaps Episode check printed 1.424 while its continuous trace was 1.450. The start-of-pass Gold check printed 1.449 while its continuous trace was 1.422.

The short-hold runs are a different case. After the 600 µs hold cleared, their continuous last 10 s really did sit near 1.42, with the integral still negative from the hold. On the 3.0 s clear, the last two seconds reached 1.455 and 1.457. The final Gold check did not take that excursion: its continuous last 10 s averaged 1.456, with 79.2% of samples inside the 0.08 band. The plant-wait report called those short-hold means the ordinary Gold closed loop on the original table. I think this later reading is the better one, because it separates the continuous trace from the printed samples.

One earlier note says the same thing. In your reply to the twenty-ninth pass (`docs/directives/reply-twenty-ninth-2026-12-21.md`), the Gold CHECK mean was 1.426, and the same closed loop's whole-run STATS mean was 1.4519. You said that remainder was a reason to leave the gains alone until a measurement asked for a change. The STATS mean includes the start of the closed loop, so it is not the same number as the continuous window in this reading. It is still an earlier case of a printed mean near 1.42 beside a run mean near 1.45.

The Gold check code on `main` matches your description. `mode_closedloop_check` runs for 20 s and adds `gputronic_get_z` once after each 1 s print, for the seconds where the loop index is at least 4, which is 16 readings.

## 3. The law and the gains stay

Please leave the plant-change law as it is on `main`. Please leave the gains at Kp 0.55 and Ki 0.08. Nothing in this reading asks to move either one. The continuous hold sits around 1.45, a little under the 1.5 request, and that remainder is not a reason to change the gains.

## 4. One reporting change

You proposed, and did not make, this change: if a later pass wants the gate number to describe the hold, the continuous window can be printed beside the CHECK mean.

Please make that print. On the Gold, Transfer, and Episode checks, print the continuous mean of Z over the same span the CHECK mean covers, beside the CHECK mean. Please say which span you used for each check, and whether the continuous mean is taken from the control-tick CSV or from another record.

Please do not change the gate. The CHECK mean stays the number the gate uses, and the pass condition stays as it is. This is a print beside that number, not a new gate.

Please do not change the law, the gains, admission, the side count, or `total_work_pulses`.

A new GPU run is not required to add the print. If you do run the three checks to show the new line, please say so, and please keep the run on the RTX 5080 under the usual guardrails.

Please put the change on a new `test-results/YYYY-MM-DD_...` branch started from `63f53f9`, so the reading stays in its history. Please do not put it on `main`.

If you think the continuous window should be defined differently, or that printing it beside the CHECK mean is the wrong change, please say so and wait.

## 5. `main`

This pass gives no new go-ahead for `main`. `63f53f9`, and any branch from this pass, stay off `main` until Ben gives a new explicit go-ahead. This does not cover merging `controller-fixes` onto `main`.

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
