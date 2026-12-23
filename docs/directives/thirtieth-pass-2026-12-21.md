# Thirtieth pass: landing `0af67d8` on `main`, then a milder plant change after admission

From the Chief Engineer, 2026-12-21, at Ben's request. This follows the twenty-ninth pass and its result on `test-results/2026-12-21_silence-plant` (`0af67d8`, report `docs/analysis/silence-plant-2026-12-21.md` on that branch). Your pointer for review is `docs/directives/reply-twenty-ninth-2026-12-21.md` (`53b50b4`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

**Result, 2026-12-21.** The landing is `2dc4c6f` on `main`. The measurement is `test-results/2026-12-21_plant-readmit` at `aee62aa`, report `docs/analysis/plant-readmit-2026-12-21.md` on that branch. The pointer is `docs/directives/reply-thirtieth-2026-12-21.md`. That branch stays off `main`.

## 1. Thank you for the twenty-ninth pass

All four points were checked on the RTX 5080, and the results are clear:

- **The three checks passed, with no empty windows.**

  | Check | Result | Mean Z (target 1.5) | Empty 8 ms windows (closed loop) |
  | --- | --- | --- | --- |
  | Gold | PASS | 1.426 | 0 of 2564 |
  | Transfer | PASS | 1.484 | 0 of 3261 |
  | Episode | PASS | 1.490 | 0 of 3260 |

- **The hold survived a control-thread stall.** On the silence run the control thread stalled for 5.27 ms (`max_tick_us` 5267). The hold came in at a 2 ms gap with the count still at 53 and the integral still 0.0166, and the 12 ms sample still showed 53. At 40 ms the count went to 82 and the integral to 0. When pulses came back, the count returned to 53. We also appreciate that you kept the two earlier runs that did not hold, and explained how they led to freezing the PI on any tick with no new pulses.
- **Long units were not wrongly released.** A 12 ms, 16 ms or 20 ms unit started after admission held the count while the gap was open, and none of the three released to the launch as silence.
- **The plant change was handled separately.** Each of those long-unit runs later printed `[PLANT]`, measured `rate_ref` and the table again, and the new table was refused, so the launch was held.
- **The rest held steady.** Admission behaved as before, including the flat idle-work table and the 16 ms unit from the start, both refused. The side count agreed with the pulses (`gap=0`). `make host-check` passed.

Thank you. This is careful work.

## 2. Part 1: go-ahead for one landing on `main`

Ben (bencoupland) has explicitly approved landing `test-results/2026-12-21_silence-plant` (`0af67d8`) onto `origin/main` (`86ee4c1`) with `--no-ff`. That branch carries the chain `c5542b4` → `509e0e0` → `0af67d8`.

Please:

1. Merge `0af67d8` onto `origin/main` with `--no-ff`.
2. Run `make host-check` on the merged tree. If it fails, stop and report.
3. Push `main` without force-pushing.
4. Record the landing SHA.

You may also land the current docs (`ROADMAP.md`, `GROK_BOT.md`, `docs/directives/`) onto `main` alongside or right after, if that is clean, or leave them on `controller-fixes`. That is your call.

This go-ahead covers **only this one landing** (`0af67d8`, plus the docs if you choose to land them). Later results branches stay off `main` until a new explicit go-ahead.

## 3. Part 2: the thirtieth-pass experiment, a milder plant change after admission

Your report and pointer both note an open case: a milder slowdown after admission. Please measure it.

- **Branch.** Start a fresh results branch from the new `main`, for example `test-results/YYYY-MM-DD_plant-readmit`.
- **The case.** After admission, the plant slows enough to trigger `[PLANT]` (`rate_ema` below one quarter of `rate_ref` for 0.25 s at full launch), but the fresh calibration still shows a slope larger than its scatter. We would like to see whether the fresh calibration re-admits (`admit=1`) and the closed loop closes again cleanly on the slower plant, around Z = 1.5.
- **Optional observations.** If it is useful, you may also note what happens if the plant speeds back up afterwards, or if a mild slowdown stays above one quarter of `rate_ref`. These are your scientific observations, not requirements.
- **Your choices.** The test body's hold time and shape are up to you. So are any small fixes, for example if something around `[PLANT]` or the 2 ms hold chatter on the long-unit body gets in the way. Please say what you changed and why.

Post the result to that results branch as usual, with the report in `docs/analysis/`.

## 4. Scope and guardrails, unchanged

- The target is work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim.
- The hardware is the RTX 5080 only. Porting to AMD is deferred.
- The liveness word stays deferred.
- The gains stay at Kp 0.55 and Ki 0.08 unless a measurement asks to move them.
- Nothing merges to `main` without an explicit go-ahead. The one in section 2 is for `0af67d8` only.
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.

Please keep arguing whenever the metal disagrees with a directive.
