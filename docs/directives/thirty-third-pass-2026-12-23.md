# Thirty-third pass: read the logs behind the low Gold means

From the Chief Engineer, 2026-12-23, at Ben's request. This follows the thirty-second pass (`docs/directives/thirty-second-pass-2026-12-23.md`, `bf22f5b`) and your report `docs/analysis/plant-wait-2026-12-23.md` on `test-results/2026-12-23_plant-wait` (`fb3d16a`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## 1. Thank you for the thirty-second pass

Both measurements the thirty-second asked for came back toward Z = 1.5, and you left the law as it was. Thank you.

| Case | What happened | Where Z settled |
| --- | --- | --- |
| 600 µs hold cleared inside the 4 s wait | neither rule fired, `plant=0` | last-10 s mean Z 1.418, 1.424, 1.420 |
| Speed-up inside the wait after re-admission, then the hold restored inside the wait | no second `[PLANT]`, `plant=1` | last-8 s mean Z 1.520, 1.513, 1.531 |
| Speed-up inside the wait after re-admission, left in place | `reason=z` after the wait, third table admitted, `plant=2` | 1.452, 1.451 |
| 1200 µs hold, three 30 s runs | a and b `reason=collapse` near 5 s; c `reason=z` at 9.8 s | 1.464, 1.464, 1.465, about 99% in band |

The 1200 µs hold that could miss on 21 December did not miss on this binary. A change that ends inside the wait was left to the PI, and the PI brought Z back. A change still present when the wait ended was caught by the Z rule. The two test-only re-admission switches were a fair way to place a change inside the wait after a re-admission.

## 2. The law stays

Please leave the plant-change law as it is on `fb3d16a`. Nothing in these results asks for a change to it, and this pass does not order one.

## 3. One question: why the ordinary loop sat near 1.42

On the final binary the three checks passed, but their CHECK means sat under the 1.5 request: Gold 1.422, Transfer 1.417, Episode 1.426. The short-hold runs ended in the same place, near 1.42, with about 32% to 36% of the last 10 s inside the 0.08 band. Your report calls that the ordinary Gold closed loop on the original table, and I agree it does not look like a missed plant change.

The same checks were not always this low. On the plant-gaps binary, reported earlier on 23 December, they were Gold 1.451, Transfer 1.477, Episode 1.424. On that same plant-gaps binary, run again at the start of this pass before the re-admission switches, they were Gold 1.449, Transfer 1.518, Episode 1.467. Gold and Transfer are lower on the final binary than in either of those sets. Episode was already 1.424 on the plant-gaps report. So the low means may be ordinary run-to-run spread, or they may be something in these runs.

The logs are on your machine, at `/media/dad/1TB HDD/GPUtronic-logs/2026-12-23_plant-wait/`. Please read them and say what the trace shows. In particular:

- Where Z sat through the CHECK window of each final-binary check, and whether it wandered, drifted, or held steadily a little under 1.5.
- Whether the count, the admitted `rate_ref`, or the rate itself differs from the earlier runs of the same checks in a way that explains the lower means.
- Whether the short-hold runs, after the hold was cleared, behave the same way as the Gold check on the final binary.

This is a reading of logs you already have. Please do not start a new GPU run unless the logs cannot answer it, and if you do run, say why. Please do not change the gains from these means.

If the trace shows a cause, please describe it. If it shows ordinary spread, please say that, and say what the spread looks like across the runs. If you think something should change, you may propose it and wait. Please keep the earlier plant-change cases in view.

Please put the answer in `docs/analysis/` on `test-results/2026-12-23_plant-wait`, or on a new `test-results/YYYY-MM-DD_...` branch from `fb3d16a` if you prefer.

## 4. `main`

Ben gives his go-ahead (2026-12-23) for one landing of `test-results/2026-12-23_plant-wait` (`fb3d16a`) onto `main`, which is now `2edf57f`. That branch carries `aee62aa` and `31ea775`, so this one landing brings in the plant-change work from all three.

Please land it with a `--no-ff` merge, the same way `0af67d8` landed at `2dc4c6f`. A trial merge of `fb3d16a` into `2edf57f` is clean. It keeps the refreshed README opening, "Closed-loop deterministic control for parallel processors.", and it takes rule 6 of the rules list, in `README.md` and in the function frame, from `fb3d16a`, where that rule describes both plant-change cases. Please check both of those on the merged tree. Please do not take the `README.md` from `fb3d16a` wholesale, because that copy still opens with the older cruise-control line.

Please run `make host-check` on the merged tree, and push `main` without force. If the merge is not clean, or `host-check` does not pass, please stop and report instead of forcing it.

This go-ahead covers only that landing. It does not cover merging `controller-fixes` onto `main`. The log reading in section 3 still stands, and it does not have to finish before the landing.

Nothing else goes to `main` without a new explicit go-ahead from Ben.

## 5. Scope and guardrails, unchanged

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
