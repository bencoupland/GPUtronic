# Seventeenth pass: land main as the single source of truth, move logs out of git, and extract a host-testable control law

This follows the fifteenth-pass results on `test-results/2026-10-18_fifteenth-pass` (`379a43e`, report `docs/analysis/fifteenth-pass-2026-10-18.md`) and the unpublished sixteenth-pass directive `docs/directives/sixteenth-pass-2026-10-22.md` (local `controller-fixes` commit `02bf0cd`, never pushed, never run). **Ordinal decision.** This is the seventeenth pass, not a replacement of the sixteenth file. The sixteenth stays in the tree as written. It is superseded as the immediate next work: its measurement items (the 47 to 49 million plant step, the display-blanking probe, the hunt on the 49 million plant, and the optional publish-period switch) are deferred, not cancelled, to a later hardware pass. Ben approved a housekeeping pass first, and unlocked the control law for a later redesign, not for this pass.

Start from that results branch at `379a43e`. The source commit on that branch is `b8089c9`. Create a new branch, `test-results/2026-11-28_seventeenth-pass`, from `379a43e`. Then bring in `docs/directives/` from the `controller-fixes` commit that adds this file (the one whose message starts with `Add seventeenth-pass directive`), so the tenth- through seventeenth-pass directives and the updated index are on the work branch. Do not merge `controller-fixes` itself into the work branch or into `main`: that branch still carries the pre-rename `GPUTronic` source and is 18 commits behind `main`. Post the work to `test-results/2026-11-28_seventeenth-pass`. Put the report at `docs/analysis/seventeenth-pass-2026-11-28.md`. If you run on a later date, use that date in the branch and the report name, and say so. Don't force-push, and don't rewrite history.

**Merging to `main` is approved for this pass.** Ben approved landing the tenth- through fifteenth-pass results on `main` so that `main` is the single source of truth, and a regular (non-force) `git push origin main` of that landing is part of this pass. After that push, the standing rule returns: never merge to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Do not delete remote branches. Do not force-push `main`, `controller-fixes`, or any results branch.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author for this pass's commits before the first one. Don't rewrite earlier commits.

## Start here

Do item 1 (work branch and inventory) first, then item 2 (land the tenth- through fifteenth-pass chain), then item 3 (retire the side results branches by copying unique docs, not by merging those stale trees), then item 4 (move `logs/` out of git), then item 5 (spelling), then item 6 (`GROK_BOT.md`), then item 7 (extract the control law and add `make host-check`), then item 8 (recreate a directives branch locally, no force-push), then the success criteria in item 9 and the report, checks, and `main` landing in item 10. The Follow-on section is not work for this pass.

This is a repository and build pass, not a hardware campaign. Do not retune Kp, Ki, Kd or the deadband, and do not change the law's math while you extract it.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the code or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (carried forward, with Ben's vision)

- **Vision.** Deterministic, load-agnostic control of aggregate throughput for parallel processors, like closed-loop fuel injection for engines, inspired by field-oriented control. GPUtronic owns the useful-work rate. The stock driver owns thermal and power. Success, for later passes, is Z held tightly in band and fast recovery under varying loads. This pass does not try to meet that metric.
- **Sharpened aim (Ben and Grok Bot, 2026-11-28).** Three refinements to the vision, for later passes, not this one:
  - **The sensor decides load-agnostic.** Today Z comes from GPUtronic's own `total_work_pulses`, so only cooperating kernels can be controlled. Truly load-agnostic control needs a useful-work measure every workload produces, such as hardware performance counters (SM active cycles, instruction issue rate, memory throughput through CUPTI or NVML). This is the lambda sensor of the system and the path to driver integration.
  - **The actuator has to buy something.** Shed SMs still spin at GPU clock, so the loop controls counted work but saves no power and frees no bandwidth. The stall-avoidance and in-phase payoff needs a shed SM that actually yields.
  - **Headline outcome is determinism.** Lead with held throughput, low jitter and low tail latency under varying load (inference serving, frame pacing, real-time control); work per watt at a held rate is the secondary story. Closest neighbours to name and differ from: NVIDIA Reflex and frame limiters (closed loop on latency), datacenter SLO schedulers, and MIG/MPS static SM partitioning. None regulate aggregate throughput inside the GPU in closed loop.
- **Z = 1.0 is the normal default.** The loop stays out of the way and runs at the plant's own free-run rate. `GPUTRONIC_GOLD_TARGET_Z` is `1.0f` on the fifteenth-pass tree. Keep it.
- **Z above 1 is an explicit margin mode.** 1.5 is that mode, set with `GPUTRONIC_TARGET_Z` or in the check gates, never as a default.
- **The clamp is a guardrail.** It should almost never trip. If it trips on real workloads, the fix is upstream.
- **The stock driver owns thermal and power. GPUtronic owns scheduling.** Keep any clock and flag logging read only.
- **Closed loop is the differentiator.** Stay standalone and loosely coupled, and add no knob a result doesn't need.
- **The control law is unlocked for a later pass, not this one.** Compiled defaults stay Kp 0.55, Ki 0.08, Kd 0, deadband 0.08. Extraction in item 7 must preserve those numbers and the current formulas.

## Where things stand

- **`main` is not the tip.** `origin/main` is `41a4598` (2026-10-17), the ninth-pass landing. Default target Z on that tree is 1.5. The newest code is `test-results/2026-10-18_fifteenth-pass` at `379a43e` (gold.cu 3333 lines, default target Z 1.0). That tip is 13 commits ahead of `main` and 0 behind it. The tenth- through fifteenth-pass results are a single chain; merging `379a43e` brings them all, including `4224435` (tenth pass).
- **Already on `main`:** `test-results/2026-10-13_fourth-pass`, `fifth-pass`, `sixth-pass`, `seventh-pass`, `eighth-pass`, `smid`, `spare-sm`, `full-pipe`, and `ninth-pass`.
- **Side results branches, not in that chain, still unique.** Do not merge these branches as-is: they are 35 to 53 commits behind `main` and would fight the current tree. Copy only the unique paths onto the work branch:
  - `test-results/2026-10-12_5080` (`42b88c9`): `docs/analysis/5080-2026-10-12.md`, `docs/analysis/5080-2026-10-12-dispatch.md`, and `logs/2026-10-12_5080/`.
  - `test-results/2026-10-12_load-imbalance` (`fa1aa9b`): `docs/analysis/load-imbalance-2026-10-12.md`.
  - `test-results/2026-10-12_t6t9` (`c7a51a2`): `docs/analysis/t6-t9-2026-10-12.md` and `logs/2026-10-12_t6t9/`.
  Do not restore the old filenames `docs/GPUTRONIC-GOLD-1.0-FUNCTION-FRAME.md` or `docs/GPUTronic-essay.md` from those branches. The live tree already has the renamed copies.
- **Leave these remotes alone:** `archive/lab-2026-10-05` and `notes/tenth-pass-suggestions-2026-10-17`. They are archive and notes, not results to land on `main`.
- **`origin/controller-fixes` is stale.** Tip `fb3405f`, 18 commits behind `main`, still the pre-rename source. Local `controller-fixes` is one commit ahead of that (`02bf0cd`, the sixteenth directive) plus this seventeenth-pass commit. Do not merge that source into `main`.
- **Logs.** On the fifteenth-pass tree, `logs/` is about 2.7 GB and is tracked. `.gitignore` does not ignore `logs/` (only `*.log` and some archive paths). History is not to be rewritten in this pass, so the blobs will remain in git history; only the tip should stop tracking them.
- **Spelling.** Since `b8b66e7` the project is spelled GPUtronic, and the control structs are `GPUtronicControl`, `GPUtronicHandle` and `GPUtronicConfig`. The `GPUTRONIC_*` environment variables are unchanged. On `379a43e`, the live source already uses GPUtronic, including the dyno-report and show generators. The stale strings are in committed generated files under `results/` (`gputronic_gold_dyno_report.txt`, `gputronic_transfer_dyno_report.txt`, `gputronic_episode_dyno_report.txt`, `gputronic_show.html`, `gputronic_show.svg`). Leave archive historical filenames and the pointer to `archive/pre-gold-2026-05/docs/GPUTronic-essay-2026-05-14.md` alone.
- **Law, as of `379a43e`.** `error = target_z - z_hat` (`src/gputronic_gold.cu` around 1468). Deadband 0.08 is a single symmetric gate, not hysteresis (`fabsf(error) < deadband` holds the count and freezes the integral). Kd is 0, so `dzdt_hat` is logged only. Kalman Q=0.0008, R=0.018, hard-coded. Rate window 8 ms, then `rate_ema = 0.70f * ema + 0.30f * inst`. Do not change these in this pass.
- **Hardware findings kept in mind, not re-run.** The fifteenth pass: counted ceiling 53.19 TFLOPS; the plant stepped from about 47.0 million to about 49.3 million once and stayed; the loop still hunts on the 49 million plant (30 s loads at 1.2 were 36.3 to 47.6 percent in band). Check gates at the end of that pass, switches unset, commanded 1.5: gold z_mean 1.498, transfer 1.495, episode 1.476, all PASS.

## Standing rules

- Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, 82-block launch, floor 2, compiled target 1.0, compiled clamp unchanged. None of these change in this pass.
- No history rewrite (`git rebase` of published commits, `git filter-repo`, `git commit --amend` of a pushed commit, or anything that changes a SHA already on the remotes). No force-push.
- `libsmctrl` stays out. No custom drivers, per-SM sleep, per-SM clock or power gating, or thermal or power logic in the controller.
- Any new switch or log stays test only and off by default. This pass should not need a new runtime switch.
- One GPU job at a time, and only if you run the optional check gates in item 10. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- Don't delete remote branches. Retire a side branch by copying its unique content and saying so in the report.

## 1. Work branch and inventory

Create `test-results/2026-11-28_seventeenth-pass` from `379a43e` and import `docs/directives/` as described above. Confirm `git merge-base --is-ancestor origin/main HEAD` and that `src/gputronic_gold.cu` has 3333 lines. List every `origin/test-results/*` branch, whether it is contained in `379a43e` or `origin/main`, and the unique paths you will copy in item 3. Put that inventory in the report. If a SHA or a unique path disagrees with the list above, the repository wins; say so and follow the repository.

## 2. Land the tenth- through fifteenth-pass chain

The work branch already is that chain once it starts at `379a43e`. Item 10 fast-forwards or merge-commits it to `main`. Do not squash. A `--no-ff` merge commit on `main` is fine and is the preferred landing, because it names the event. Record the landing SHA in the report. After the landing, `main` must contain `379a43e` as an ancestor, plus this pass's housekeeping commits.

## 3. Retire the side results branches

Copy the unique analysis documents listed above onto the work branch so they live with the rest of `docs/analysis/`. Copy the unique log directories onto the work branch only so item 4 can move them out of git with the rest of `logs/` (they should end up in the external log store, not stay tracked). Leave the remote side branches in place. Do not merge `test-results/2026-10-12_5080`, `..._load-imbalance`, or `..._t6t9` into the work branch or into `main`.

## 4. Move logs out of git

Copy the working-tree `logs/` directory to a location outside the repository first, then remove it from the index, then ignore it.

- Preferred store: a sibling directory, `../GPUtronic-logs/`, with the same inner names (`2026-10-18_fifteenth-pass/`, `2026-10-12_5080/`, and so on). If that path isn't writable, use another path outside the repo and name it in the report and in `GROK_BOT.md`.
- Copy, then check that the copy has the same file count and total size as `logs/` in the work tree, before you touch the index.
- Then `git rm -r --cached logs/` (or equivalent) and add `logs/` to `.gitignore`. Do not `git rm` the working-tree files until the copy has been checked. A later `git clean` that would delete the only copy is a failure, not a cleanup.
- Do not rewrite history. It is expected that `git clone` will still download historical log blobs until a later, separately approved history rewrite.
- Add a short pointer, `docs/LOGS.md`, that says run logs are stored outside the repository, gives the path you used, and tells a later pass not to add `logs/` back.

## 5. Spelling

On the live tree and in committed generated artifacts, the project name is GPUtronic, never GPUTronic. Edit the five stale `results/` files listed above so their titles match the generators. Leave archive filenames, historical quotes, and the archive essay path alone. Report any remaining `GPUTronic` hits outside `archive/` and `logs/`.

## 6. Update `GROK_BOT.md`

Rewrite the "Current state" section so it is true after this pass. It must say, at least:

- `main` is the single source of truth, and give the landing SHA once you have it.
- The code on `main` is the fifteenth-pass tree (`379a43e`) plus this pass's housekeeping. Default target Z is 1.0. Check gates still command 1.5.
- Compiled law defaults are unchanged (Kp 0.55, Ki 0.08, Kd 0, deadband 0.08). Ben unlocked them for a later redesign pass; do not change them until that pass's directive says to.
- The sixteenth-pass measurement work is written in `docs/directives/sixteenth-pass-2026-10-22.md` and is deferred, not cancelled.
- Logs are not tracked at the tip; point at `docs/LOGS.md`.
- `origin/controller-fixes` is stale (pre-rename source). Until Ben approves a force-push or a rename, new directives after this landing live on `controller-fixes-2026-11` (item 8) and on `main` once merged. Grok Build should read `GROK_BOT.md` and `docs/directives/` from `main`.
- `make host-check` is the CPU-only gate and does not need a GPU.

Keep the opening "How the two agents work together" rules, except where they assume every task is a hardware results branch and that Grok Bot only ever pushes `controller-fixes`. Results of a hardware pass still go to `test-results/YYYY-MM-DD_description`. This pass's result is the landing on `main` plus the results branch.

## 7. Extract the control law and add a CPU-only check

If feasible, move the host control law out of `src/gputronic_gold.cu` into a plain-C unit that compiles without CUDA or `nvcc`. This is an extraction, not a redesign.

- New files, unless you have a better layout you argue for: `include/gputronic_law.h`, `src/gputronic_law.c`, and `tests/test_gputronic_law.c`.
- Extract at least: `kalman_update`; `gold_set_iclamp`; and the closed-loop block that computes `error`, applies the deadband (hold count, freeze integral), integrates with the current anti-windup, forms `u` and `n_cmd` (`floorf(nf + 0.5f)`), and updates the move statistics you need to keep the binary's `[STATS]` line honest. Pulling the 8 ms rate window, the EMA, Z formation, and `gold_fit_table` into the same unit is welcome if it stays behavior-identical and still host-compilable.
- The extracted API should take a small state struct, not `GPUtronicHandle` and not CUDA types. `src/gputronic_gold.cu` should call that API so the GPU binary and the host test share one implementation.
- Preserve the math, the `float` types, the constants, and the comparison (`<` vs `>=`) on the deadband. No hysteresis, no new filter, no gain change.
- Add a Makefile target, `make host-check`, that builds and runs the test with `HOSTCC` (default `gcc`), `-Wall -Wextra`, and `-lm`, and that does not invoke `nvcc` or include CUDA headers. `make gold` and the existing GPU targets stay as they are and should link the same law object (through `nvcc` or `gcc -c`, your choice, argued in the report if it is unusual).
- The host test should prove, with no GPU: inside the deadband, the commanded SM count and the integral do not change; outside it, a positive error drops the count and a negative error raises it; the integral is frozen inside the band and is clamped at `iclamp`; a Kalman update is finite and moves `z_hat` toward the measurement; and at least two golden numeric cases for a known `(n_ff, sms_per_u, dt, error, Kp, Ki, deadband)` tuple, with expected `n_cmd` and integral written out in the test.
- If a full extraction is blocked, ship the largest still-identical extract that `make host-check` can compile and run, and argue the rest in the report. A reasoned deferral of part of the extract counts as a result. A behavior change does not.

## 8. Recreate the directives branch locally, no force-push

After the work is on the results branch (and after the `main` landing in item 10), create a local branch `controller-fixes-2026-11` from that new `main` tip, so future directives start from the current tree. You may push `controller-fixes-2026-11` with a regular push. Do not force-push `origin/controller-fixes`, and do not delete it. Say in the report that replacing the remote `controller-fixes` name is a later, separately approved decision.

## 9. What success looks like

These are criteria, not predictions.

- **Ordinal and sixteenth.** The sixteenth-pass file is still in the tree, unmodified in substance. The report states that it is superseded as the immediate next work and that its measurement items are deferred, not cancelled.
- **`main` is the source of truth.** `379a43e` is an ancestor of `origin/main`. The tenth- through fifteenth-pass analysis notes that were on that chain are on `main`. The unique side-branch documents listed in item 3 are on `main`. `origin/main` was updated with a regular push. No force-push was used.
- **Logs.** `logs/` is not tracked at the tip (`git ls-files logs` is empty). `.gitignore` lists `logs/`. A checked copy lives outside the repo, and `docs/LOGS.md` names the path. History was not rewritten.
- **Spelling.** No remaining `GPUTronic` in live source, live docs, or committed `results/` artifacts, outside archive paths and historical quotations.
- **`GROK_BOT.md`.** The current-state section matches the tree after the landing.
- **Host check.** `make host-check` builds with `gcc` and passes on a machine with no CUDA toolkit. The GPU binaries, if you can build them, still call the extracted law. The law's numbers were not changed.
- **Directives branch.** `controller-fixes-2026-11` exists from the new `main` tip. `origin/controller-fixes` was not force-pushed.
- **No regressions.** With every switch unset, `[CTRL]` still shows target 1.00, Kp 0.550, Ki 0.0800, Kd 0.0000, deadband 0.080, and no new-switch line. If a GPU is available, the three check gates pass at commanded 1.5; if it isn't, say so and rely on `make host-check`.
- **Standing merge rule restored.** After the approved `main` landing, no further merge to `main` was made.

## 10. Report and checks

Report at `docs/analysis/seventeenth-pass-2026-11-28.md`. Include the inventory, every SHA you landed or created, the external log path and the copy check, the remaining `GPUTronic` search, the extracted-law file list and any argument about scope, the `make host-check` output, whether GPU builds or check gates ran, and a yes or no for each item-9 criterion.

Checks:

- `make host-check` passes without `nvcc`.
- If the CUDA toolkit is present, `make gold`, `make transfer` and `make episode` still build. If a GPU is present, they pass `CHECK` with every switch unset, and you record the mean Z beside the fifteenth pass's 1.498, 1.495 and 1.476. If either is missing, say which and stop there; that is not a failure of this pass.
- `git ls-files logs` is empty on the landed `main` tip. `git check-ignore -v logs/` shows the new rule.
- `git ls-remote origin` shows the updated `main` and the new results branch. It does not show a force-update of `controller-fixes` or of any results branch. `main` and every earlier results branch keep their existing SHAs as ancestors; only `main` moves forward.

Landing and push, in this order, only after the checks above that do not depend on a GPU have passed:

1. Fast-forward or `--no-ff` merge `test-results/2026-11-28_seventeenth-pass` into `main`.
2. `git push origin test-results/2026-11-28_seventeenth-pass`.
3. `git push origin main`.
4. Optionally `git push origin controller-fixes-2026-11`.

Do not `git push --force` or `git push --force-with-lease`.

## Follow-on (not this pass)

These are planned next passes, written here so the order is visible. Do not start them in this pass. They will get their own directives.

- **Eighteenth pass, offline simulator.** Build a host-only plant model around the extracted law: the 8 ms rate window and EMA, measured open-loop `z_raw` noise (SD about 0.018 to 0.035 at Z near 1, larger at Z 1.5), the 136 ms wave on the 47 million plant and the 48 ms lag on the 49 million plant, the 4.7 percent mid-session plant step, and the 7.9 ms first-change / 24 to 32 ms half-change dead time from the fifteenth-pass loads. Drive the current law with the existing 1.2 load-step and 60 s ramp protocols and report in-band share, SM-move counts, and settle time. No GPU required. This is where candidate laws are tried before they burn 5080 time.
- **Nineteenth pass, controller redesign.** Now that the law is unlocked, replace the deadband gate with true hysteresis or a deadband on the commanded count, move the decision to once per rate window (not once per 10 µs tick), use a velocity or incremental form, give the integral a usable time constant on the order of 1 to 2 s, and keep or replace the Kalman filter with a window-synchronous smoother (`dZ/dt` stays unused unless a measured Kd is justified). The success metric is Ben's: Z held tightly in band, and fast recovery under varying loads, in a load-agnostic way. Confirm on the 5080 with the same load-step and ramp protocols, gains and thresholds recorded and justified.
- **Later, sensor and actuator passes.** After the redesign holds Z on the counted-work sensor: (a) a read-only pass that logs candidate hardware-counter work measures beside `total_work_pulses` and reports which one tracks it best across at least two different workloads; (b) a pass that makes shed SMs yield (sleep or exit rather than spin) and measures power, bandwidth and co-runner effect at a held Z. Both get their own directives.
- **Deferred sixteenth-pass measurement.** After, or in parallel with, the redesign, the unpublished sixteenth items are still the way to catch the 47 to 49 million plant step and to say where the hunt on the 49 million plant comes from. Item 2b of that directive (display blanking) still needs Ben's written go-ahead before anyone changes the desktop. Until then, display state stays read only.
