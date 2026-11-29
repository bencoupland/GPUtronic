# Eighteenth pass: host-only simulator of the current law on the fifteenth-pass plant

This follows the seventeenth-pass landing on `main` (`7e8a957`, stamp `4117e4f`, tip `103cd7c`, report `docs/analysis/seventeenth-pass-2026-11-29.md`, including "Notes for the next directive"). Start from `origin/main` at `103cd7c`. Do not start from `test-results/2026-11-29_seventeenth-pass` at `819b3ee` (that tip lacks the notes). The directives branch is `controller-fixes` (current tree, a fast-forward of `103cd7c` plus documentation). Create `test-results/2026-11-29_eighteenth-pass` from `103cd7c`, then do item 0. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Put the report at `docs/analysis/eighteenth-pass-2026-11-29.md`.

**Docs-only landing on `main` is approved at the start of this pass.** Ben approved a regular (non-force) push to `main` of exactly `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/`, so `main`'s `GROK_BOT.md` no longer points at the retired `controller-fixes-2026-11` name. The simulator itself must not merge to `main`. The seventeenth pass's go-ahead does not cover the simulator. Do not force-push `controller-fixes`; it is the live directives branch. Do not rewrite history.

This is a host-only pass. No GPU is required, and a missing CUDA toolkit is not a failure. Do not change the compiled law or the gains. The law is unlocked for the nineteenth-pass redesign, not for this pass. Do not start the nineteenth, the later sensor or actuator passes, or the deferred sixteenth measurement.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit. Don't rewrite earlier commits.

## Start here

Do item 0 (bring the docs onto the results branch and land them on `main`) first, then item 1 (the missing window test), then item 2 (simulator architecture), then item 3 (the measured plant), then item 4 (the three cases), then item 5 (validation against the fifteenth-pass closed loop), then item 6 (the harness hook only), then the success criteria in item 7 and the report and checks in item 8.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the code, the fifteenth-pass report, or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (context)

- **Vision.** Deterministic, load-agnostic control of aggregate throughput for parallel processors, like closed-loop fuel injection, inspired by field-oriented control. Success, for later passes, is Z held tightly in band and fast recovery under varying loads.
- **Sharpened aim (Ben and Grok Bot, 2026-11-28), context only, not work for this pass.** (1) The sensor decides load-agnostic: today's Z comes from `total_work_pulses`, so only cooperating kernels are controlled; a later pass looks at hardware-counter measures. (2) The actuator has to buy something: shed SMs still spin, so a later pass makes a shed SM yield. (3) The headline is determinism (held throughput, low jitter, low tail latency); work per watt at a held rate is secondary. This pass models the current counted-pulse plant and the current law only.
- **Z = 1.0 is the compiled default.** Z 1.5 is an explicit margin mode. The clamp is a guardrail. The stock driver owns thermal and power.
- **Compiled defaults stay** Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs. The seventeenth-pass transfer gate mean of 1.521 is not a reason to retune.

## Standing rules

- Link `include/gputronic_law.h` and `src/gputronic_law.c`. Do not reimplement Kalman, the PI tick, the clamp, the rate window, the EMA, or the fit table. `make host-check` remains the oracle for those formulas.
- The plant forms Z, then calls the law, then clamps `n_cmd` onto `[sm_floor, num_sm]`. `gputronic_law_pi_tick` returns the pre-clamp command and can go negative; gold.cu applies that clamp after the call. The simulator must do the same.
- Keep the 10 µs control tick and the 8 ms held rate window, the 0.70/0.30 EMA, and the Kalman filter, as on `main`. One decision per window is the nineteenth pass, not this one.
- Plant parameters come from measured files, cited in the report. Do not invent a mechanism for the 47 to 49 million step. The model may schedule a step of that size. It does not name a cause.
- If a validation metric misses, report why. Do not tune the plant to fit the closed-loop scores.
- No candidate laws this pass. Item 6 adds only a hook.
- New logs go in the store named by `docs/LOGS.md`, not back into git. Simulator CSVs and the summary may be committed under `results/` or `docs/analysis/` if they are small; do not add `logs/` back.
- Display blanking still needs Ben's written yes and is out of scope here.

## 0. Docs onto the results branch, then a docs-only landing on `main`

`controller-fixes` at the start of this pass is a fast-forward of `103cd7c` with only documentation changes: `ROADMAP.md`, the `GROK_BOT.md` pointer update, and `docs/directives/` (including this file). Bring those files onto the results branch from `controller-fixes` (docs only; `git checkout origin/controller-fixes -- ROADMAP.md GROK_BOT.md docs/directives/` and commit, or fast-forward to the `controller-fixes` tip). Prefer keeping the existing SHAs.

Then land exactly that docs tip on `main` with a regular, non-force push. If `main` is still `103cd7c`, `git merge --ff-only origin/controller-fixes` (or a push of that tip to `main`) is the landing. After it, `main` has `ROADMAP.md` and a `GROK_BOT.md` that names `controller-fixes`, and `git merge-base --is-ancestor 103cd7c origin/main` still holds.

Build the simulator on the results branch from that same docs tip. Do not push later simulator commits to `main`. Do not force-push `controller-fixes`.

## 1. Work branch and the missing window test

The results branch already exists from item 0. Add a test to `tests/test_gputronic_law.c` for the 8 ms window edge the seventeenth report described and the review noted was missing: a tick of `0.003f` plus a tick of `0.005f` sums to just under 8 ms and must not close; contrast with two ticks of `0.004f`, which do close. Keep the existing bit-exact cases. `make host-check` must still pass with `gcc` and must not invoke `nvcc`.

## 2. Simulator architecture

Add a host-only program that links the same `gputronic_law.o` the unit test uses. Suggested layout, unless you argue for a better one: `src/gputronic_sim.c` (or a small `sim/` directory) and `make sim`.

Each tick, in this order: advance the plant by `dt` (10 µs nominal), form Z from the plant rate and `rate_ref` the way `control_thread` does after the rate window and EMA (`Z = rate_ref / (rate_ema + 1)`, then the same floor/ceiling and Kalman path as Gold when Kalman is on), call `gputronic_law_pi_tick`, clamp `n_cmd` onto `[2, 82]`, and feed the clamped count back into the plant. Do not call `gputronic_gold.cu`.

`make sim` runs the primary case and writes a per-window or per-tick CSV (say whether you downsampled, and why) plus a short summary: in-band share, SM-move count, settle time, overshoot, and Z SD, for the whole run and for each hold. `make sim-check` is a deterministic, short validation of the primary case against the tolerances in item 5, plus a smoke of the other two cases. You may fold `sim-check` into `host-check` only if it stays fast and still needs no CUDA; otherwise keep them separate and say so. Both targets use `HOSTCC` (default `gcc`) and `-lm` only.

Seeds are deterministic and recorded in the summary. The same command must reproduce the same CSV.

## 3. The measured plant

Build the plant from these sources only. Cite the file and section for every number you use. If a trace and the report disagree, say so and follow the trace.

| Feature | Source | What to use |
| --- | --- | --- |
| 1.2 load and 60 s ramp protocols | `docs/directives/fifteenth-pass-2026-10-18.md` items 5 and 4; recap in `docs/analysis/seventeenth-pass-2026-11-29.md` | 15 s at scale 1.0, 30 s at 1.2, 30 s at 1.0; 60 s ramp through the load file, target 1.5 for the primary and compiled-clamp cases |
| Closed-loop scores to match | `docs/analysis/fifteenth-pass-2026-10-18.md` section 5, the sentence "Each 30 s load is 36 to 48 percent in band, with 467 to 621 tick moves"; table rows `a1`/`b1`/`a2`/`b2` load | In-band share and tick moves on the 30 s load hold. Last-10 s figures are context, not the validation target |
| Z SD | `logs/2026-10-18_fifteenth-pass/conf-a1.txt` `[STATS]` (copy at the path in `docs/LOGS.md`, or `379a43e:logs/2026-10-18_fifteenth-pass/conf-a1.txt`): `mean_Z=1.5077 std_Z=0.0839`, whole capture, `sm_moves=839` | Prefer a load-window Z SD computed from the conf-* traces, and say which window. If you use the whole-capture 0.0839, say so |
| Dead time | Same section 5 table: first Z change 7.86–7.92 ms, half the change 23.86–31.87 ms | First change about one 8.03 ms window; half-change three to four windows |
| Open-loop noise | Section 1 of that report (`floor-fw` z_raw SD 0.03561, `ceil-hold` 0.01761; more in sections 2–3) | SD about 0.018 to 0.035 near Z 1, larger at Z 1.5 if the traces show that. Fit the generator to the open-loop traces, not to the closed-loop scores |
| 136 ms wave, 47 million plant | Sections 2–3; `sms-desc-2` opening base 578,669 per SM, ac136 0.558, lag 136 ms | Present on the 47 million plant wherever z_raw moves |
| 48 ms lag, 49 million plant | Section 3, `sms-desc-2` closing base 602,128 per SM, lag 48 ms; section 5 loads, strongest lag of Z and of the count 72 ms | The 49 million plant is the one the confirmations ran on |
| 4.7 percent step | Section 3: `sms-desc-2` calibrated at 46,699,180; opening 578,669 per SM, closing 602,128 per SM | Schedule a step of that size if a case needs both plants. Do not invent a cause |
| SM-to-rate gain | Section 5 `conf-a1` calibration (`[CAL] cuda target Z=1.50 → n_ff=56.2 dZ/dn=0.0331 sms_per_u=30.2`, clamp 15 → `iclamp=6.207`); `gputronic_law_fit_table` for any table you rebuild | Primary case uses that n_ff / sms_per_u / iclamp, or a fit of the same probe points that Gold would use |
| Launch and floor | Fifteenth-pass standing rules; `GPUTRONIC_SM_FLOOR` is 2, launch 82 | After the law tick, clamp onto `[2, 82]` |

Traces, if you need them: `/media/dad/1TB HDD/GPUtronic-logs/2026-10-18_fifteenth-pass/` as named in `docs/LOGS.md`, or the same tree at `379a43e:logs/2026-10-18_fifteenth-pass/` (history was not rewritten). A machine without that disk can still read the git copy.

## 4. Cases to run

1. **Primary (the match).** `GPUTRONIC_ICLAMP_SMS=15`, target 1.5, 82-block launch, floor 2, Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, 10 µs tick, 8 ms window. The 1.2 load-step protocol and the 60 s ramp, on the 49 million plant (the confirmation plant). This is the case item 5 validates.
2. **Compiled clamp, secondary.** The same 1.5 load step and ramp, but the compiled clamp (about 3.28 SMs on an 82-block launch, `gputronic_law_iclamp` with no SM override). Report in-band share, moves, settle, overshoot, Z SD, and whether the integral sits on the rail. The thirteenth and twelfth passes saw this clamp trip on a 1.2 step; say whether the model does too. Do not retune to make it pretty.
3. **Z = 1.0 default.** Compiled target 1.0, compiled clamp, same plant otherwise, a quiet hold and a 1.2 load. The loop should stay mostly in band and move less than case 1, because free-run Z is already near 1. Report the same metrics.

Record the seed, the clamp in SMs and in integral units, n_ff, and sms_per_u for each case.

## 5. Validation against the fifteenth-pass closed loop

The primary 30 s load is the test. Compare it to section 5 of `docs/analysis/fifteenth-pass-2026-10-18.md`.

Tolerances, computed the same way that report defined "in band" (`|z_hat − target| ≤ 0.08` after rounding the absolute error to five decimal places) and "tick moves":

- In-band share on the 30 s load: inside 36–48%, or within 10 percentage points of that interval.
- Tick moves on the 30 s load: inside 467–621, or within 30% of that interval.
- Z SD: within 0.03 of the number you are comparing to (0.0839 if you use the conf-a1 whole-capture `[STATS]`, or the load-window SD you compute from the traces).

If the model misses a tolerance, do not add hidden noise, stretch the dead time, or retune sms_per_u to close the gap. Leave the plant at the measured values, report the miss and a diagnosis, and still ship the CSVs. That is a result. A model that hits the scores only after fitting to them is a failure.

Also report settle time, overshoot, and the last-10 s in-band share as diagnostics, next to the measured last-10 s figures (78–94% on those loads). The 60 s ramp is a diagnostic too: the fifteenth pass found the count path has memory and the plant rate does not (`docs/analysis/fifteenth-pass-2026-10-18.md` section 4). Say whether the model shows that.

## 6. Harness hook, no candidate laws

Give the simulator a single law hook (a function pointer, or a small `GPUtronicLawVtable` in the header) so the nineteenth pass can drop in a different tick without editing the plant. The current tick is `gputronic_law_pi_tick` plus the caller's SM clamp. Wire only that implementation. Do not add hysteresis, a per-window decision, a velocity form, or any other redesigned law, not even as a no-claim smoke example. Do not evaluate alternate laws.

## 7. What success looks like

These are criteria, not predictions.

- **Branch and rule.** Work is on `test-results/2026-11-29_eighteenth-pass` (or the dated equivalent). The docs tip is on `main` as a regular fast-forward of `103cd7c`. Simulator commits are not on `main`. No force-push. `controller-fixes` is the live directives branch and was not force-pushed by this pass.
- **Law unchanged.** `src/gputronic_law.c` formulas are the ones on `103cd7c`, except any typo-class bug you found and argued. Gains and defaults are unchanged. `make host-check` passes and includes the 0.003+0.005 window case.
- **One implementation.** The simulator links `gputronic_law.o`. It forms Z, calls the law, then clamps SMs. Tick and window match `main`.
- **Measured plant.** Every plant parameter is cited. The 4.7 percent step has no invented cause. Seeds are recorded and a rerun matches.
- **Three cases.** Primary, compiled-clamp, and Z = 1.0 were run, with CSV and the metrics above.
- **Validation.** The primary load is compared to the fifteenth-pass section 5 numbers under the tolerances in item 5. A miss is explained, not fitted.
- **Hook only.** The vtable or function pointer exists. No candidate law is implemented or scored.
- **No later passes started.** No redesign, no sensor or actuator work, no sixteenth measurement, no desktop change.

## 8. Report and checks

Report at `docs/analysis/eighteenth-pass-2026-11-29.md`. Include the architecture, the citations, the seeds, a table of the three cases against the fifteenth-pass figures, any miss and its diagnosis, the hook, and a yes or no for each item-7 criterion.

Checks:

- `make host-check` passes with `gcc` and no `nvcc`, and fails if you temporarily break the new 0.003+0.005 case (fix it again before you commit).
- `make sim` and `make sim-check` run without a GPU or a CUDA toolkit.
- `git ls-files logs` is still empty. `.gitignore` still lists `logs/`.
- After item 0, `git ls-remote origin` shows `main` at the docs tip (a fast-forward of `103cd7c`; `ROADMAP.md` is on that tree) and `controller-fixes` at the same docs tip, or still at that tip if you have not added further directive commits. It does not show `controller-fixes-2026-11`. It does not show `controller-fixes` at `29e0547`. After the simulator work, push the results branch. Do not push simulator commits to `main`. Do not force-push `controller-fixes`.

## Follow-on (not this pass)

The nineteenth pass is the redesign the law was unlocked for: hysteresis or a deadband on the commanded count, one decision per rate window, a velocity or incremental form, and a usable integral time constant, dropped into this hook. Confirm on the 5080 only after the simulator has a baseline. Sensor and actuator passes, and the deferred sixteenth measurement, stay later. Display blanking still needs Ben's written yes.
