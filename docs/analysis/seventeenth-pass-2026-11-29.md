# Seventeenth pass, 2026-11-29

This is a repository and build pass. The control math was not changed. Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, the 82-block launch, floor 2, compiled target Z 1.0, and the compiled clamp stayed. The eighteenth-pass simulator and the nineteenth-pass redesign were not started.

The directive file is `docs/directives/seventeenth-pass-2026-11-28.md`, brought in from `origin/controller-fixes` at `29e0547`. The run date is 2026-11-29, so the branch is `test-results/2026-11-29_seventeenth-pass` and this note uses that date. The directive said to do that when the run is later than the filename.

The branch starts at `379a43e`. `origin/main` (`41a4598`) is an ancestor of that commit. `src/gputronic_gold.cu` at `379a43e` is 3333 lines. After the extract below it is 3302 lines, because the formulas moved into `src/gputronic_law.c`.

## Where the directive and the repository disagree

The directive text says `origin/controller-fixes` is `fb3405f`, and that the sixteenth-pass commit `02bf0cd` was never pushed. On 2026-11-29 the repository says otherwise. `02bf0cd` is on `origin/controller-fixes`. The tip is `29e0547` (`Seventeenth-pass directive: add sharpened aim...`), whose parent is `a1e065c` (`Add seventeenth-pass directive...`). Against `origin/main` at `41a4598`, that tip has 14 commits `main` does not have, and `main` has 18 commits the directive branch does not have. The "18 commits behind" figure in the directive matches that second count. The tip SHA does not.

The sixteenth-pass file itself is the file from `origin/controller-fixes`, unmodified. The index sentence in `docs/directives/README.md` was corrected so it no longer says `02bf0cd` was never pushed. The seventeenth-pass directive file still says "never pushed" and still names `fb3405f`. That file is the record of what was asked, and it was left as uploaded.

`controller-fixes` was not merged. The old filenames `docs/GPUTRONIC-GOLD-1.0-FUNCTION-FRAME.md` and `docs/GPUTronic-essay.md` were not restored. `archive/lab-2026-10-05` and `notes/tenth-pass-suggestions-2026-10-17` were left alone.

## Inventory

`origin/test-results/*` on 2026-11-29. "In 379a43e" and "in origin/main" are ancestor checks.

| SHA | In `379a43e` | In `origin/main` | Branch |
| --- | --- | --- | --- |
| `42b88c9` | no | no | `test-results/2026-10-12_5080` |
| `fa1aa9b` | no | no | `test-results/2026-10-12_load-imbalance` |
| `c7a51a2` | no | no | `test-results/2026-10-12_t6t9` |
| `876c004` | yes | yes | `test-results/2026-10-13_fourth-pass` |
| `1a8fdd3` | yes | yes | `test-results/2026-10-13_fifth-pass` |
| `eaa9cb1` | yes | yes | `test-results/2026-10-13_sixth-pass` |
| `863898a` | yes | yes | `test-results/2026-10-13_seventh-pass` |
| `001d87a` | yes | yes | `test-results/2026-10-13_eighth-pass` |
| `5cd317e` | yes | yes | `test-results/2026-10-13_smid` |
| `2d32ba8` | yes | yes | `test-results/2026-10-13_spare-sm` |
| `61dcdf9` | yes | yes | `test-results/2026-10-13_full-pipe` |
| `e818644` | yes | yes | `test-results/2026-10-13_ninth-pass` |
| `4224435` | yes | no | `test-results/2026-10-17_tenth-pass` |
| `740efea` | yes | no | `test-results/2026-10-17_tenth-pass-continued` |
| `1647954` | yes | no | `test-results/2026-10-18_eleventh-pass` |
| `add4304` | yes | no | `test-results/2026-10-18_twelfth-pass` |
| `0255d1d` | yes | no | `test-results/2026-10-18_thirteenth-pass` |
| `74601ce` | yes | no | `test-results/2026-10-18_fourteenth-pass` |
| `379a43e` | yes | no | `test-results/2026-10-18_fifteenth-pass` |

The tenth- through fifteenth-pass notes are already on `379a43e`, so the landing of this branch brings them. The three side branches were not merged. Their unique notes were copied:

- `docs/analysis/5080-2026-10-12.md` and `docs/analysis/5080-2026-10-12-dispatch.md` from `42b88c9`
- `docs/analysis/load-imbalance-2026-10-12.md` from `fa1aa9b`
- `docs/analysis/t6-t9-2026-10-12.md` from `c7a51a2`

`logs/2026-10-12_5080/` and `logs/2026-10-12_t6t9/` were extracted with `git archive` into the work tree and were never `git add`ed. This pass does not add those blobs. They are in the external store with the rest of `logs/`. The remote side branches stay where they are.

## SHAs created here

Parent of the first commit is `379a43e`.

| SHA | Commit |
| --- | --- |
| `a6279e1` | Directives from tenth through seventeenth, the index correction, and the four side-branch notes |
| `6f56504` | The five results titles spelled GPUtronic |
| `0c1ef83` | Host law extract, `make host-check`, function frame, README |
| `c3ac031` | `logs/` removed from the index, `logs/` ignored, `docs/LOGS.md` |
| 819b3ee | This note and the `GROK_BOT.md` rewrite |

The landing merge is 7e8a957. It is a `--no-ff` merge. Its first parent is `41a4598`. Its second parent is the results-branch tip. The lab checkout was local `main` at `b8b66e7`, 20 commits behind `origin/main`, so the landing fast-forwards that checkout to `41a4598` and then makes the merge. A stamp commit on `main` writes the merge SHA into this note, into `GROK_BOT.md`, and into the directives index. `controller-fixes-2026-11` is cut from that stamp. Replacing the remote name `controller-fixes` is a later decision. `origin/controller-fixes` is not force-pushed and is not deleted.

## Logs

The work tree was copied to `/media/dad/1TB HDD/GPUtronic-logs/` before the index was touched. Inner names are unchanged (`2026-10-18_fifteenth-pass/`, `2026-10-12_5080/`, and the rest). On 2026-11-29 both trees had 2167 files and 2959455078 bytes. `git ls-files logs` is empty. `git check-ignore -v logs/` reports `.gitignore:2:logs/`. History was not rewritten. A fresh clone still downloads the old log blobs. `docs/LOGS.md` names the path and tells a later pass not to add `logs/` back.

## Spelling

The five committed titles now match the generators:

- `results/gputronic_gold_dyno_report.txt` — `GPUtronic Gold Dyno Report`
- `results/gputronic_transfer_dyno_report.txt` — `GPUtronic Transfer Dyno Report`
- `results/gputronic_episode_dyno_report.txt` — `GPUtronic Episode Dyno Report`
- `results/gputronic_show.html` — `<title>GPUtronic</title>`
- `results/gputronic_show.svg` — `GPUtronic — aggregate rate`

The check runs rewrote the dyno reports, the dyno summary CSVs, and the closed-loop reports with this session's numbers. Those overwrites were put back. The committed dyno reports keep their historical rates. Only the title line changed. The new check CSVs under `results/` were not added.

`git grep GPUTronic`, excluding `archive/` and `logs/`, hits historical quotations:

- `docs/GPUtronic-essay.md` names `archive/pre-gold-2026-05/docs/GPUTronic-essay-2026-05-14.md`
- `docs/analysis/ninth-pass-2026-10-13.md` quotes that old string as a finding of the spelling pass
- `docs/directives/README.md` and `docs/directives/seventeenth-pass-2026-11-28.md` name the pre-rename source and the old filenames this pass was told to leave or to report

Live source and the five committed results artifacts do not contain `GPUTronic`. On-disk logs still contain older banners. Those files are historical log text, and they are no longer tracked.

## Extracted law

Files: `include/gputronic_law.h`, `src/gputronic_law.c`, `tests/test_gputronic_law.c`.

Extracted, and called from the old names in `src/gputronic_gold.cu`:

- `gputronic_law_kalman_update` from `kalman_update`. Q = 0.0008, R = 0.018, explicit `F P F^T + Q`.
- `gputronic_law_iclamp` and `gputronic_law_iclamp_sms_env` from `gold_set_iclamp`. The 0.04 fraction is `GPUTRONIC_LAW_INTEGRAL_SMS_FRAC`. A `static_assert` in the `.cu` file checks it against `GPUTRONIC_GOLD_INTEGRAL_SMS_FRAC`.
- `gputronic_law_pi_tick`, the closed-loop block: deadband `fabsf(error) < deadband` holds the count and freezes the integral, integrate `error * dt`, clamp the integral to `±iclamp`, anti-windup when the trial count is below the floor while the error is positive or above the launch count while the error is negative, `n = floorf(nf + 0.5f)`, and the move statistics that feed `[STATS]`.
- `gputronic_law_rate_tick`, the 8 ms window and the 0.70/0.30 EMA.
- `gputronic_law_fit_table` from `gold_fit_table`, including the same `[CAL]` lines.

Left in `control_thread`, on purpose. Z is formed there from the selected sensor, and the bumpless transfer between open loop and closed loop reads the handle and the mode. Those are not a pure function of the PI state. The directive's minimum was the Kalman update, the clamp, and the PI block. The rate window and the fit were pure float math, so they moved. The caller's clamp of `n_cmd` onto `[floor, num_sm]`, and `st_loop`, stay in Gold. The PI function still returns the pre-clamp command, including the old assignment to `num_sm` when the trial is outside that range, so the anti-windup test sees the same value it saw before.

`make host-check` compiles with `HOSTCC` (`gcc`), `-Wall -Wextra -O2 -Iinclude`, and `-lm`. The recipe does not call `nvcc` and the law header does not include a CUDA header. The GPU link uses that same `gcc -O2` object. `nvcc -O3 --use_fast_math` stays on the device translation unit. Host codegen of the PI cases matched across `gcc -O2`, `gcc -O3`, and `nvcc -O3 --use_fast_math`, so one object is the implementation both binaries run. `nm` on `build/gputronic_gold` shows `T` for all six `gputronic_law_*` functions. The static library contains the undefined references from the `.cu` file and the definitions from `gputronic_law.o`.

The function frame and the copy at the end of `README.md` each gained one Code line on F-05, F-08, F-09, and F-10. From the shared heading `# GPUtronic 1.0 Gold: Function Reference` the two copies are identical.

`make host-check` printed:

```
host-check PASS
```

The test covers a deadband hold, a positive error dropping the count, a negative error raising it, the integral clamp, anti-windup at the floor, a finite Kalman step, the 8 ms window, and one fit of `n_ff` and `sms_per_u`. Two expectations follow the old float rules. An override clamp of `15 / (0.08f * 30.0f)` is one ulp above the 6.25 literal, and the test expects the division. Two ticks of `(double)0.004f` sum to a value that closes the 8 ms window. A tick of `0.003f` plus a tick of `0.005f` sums to just under 8 ms and does not close it. That is the old `>=` on doubles.

## Checks, measured on this machine

`make host-check` passed, as above. `make gold`, `make transfer`, and `make episode` built with CUDA 12.8 for `sm_120`. The gold compile line was clean. The library build still warns that `mode_run`, `mode_guest`, `mode_dyno`, `mode_step`, `mode_closedloop_check`, and `usage` are unused under `GPUTRONIC_NO_MAIN`. `gputronic_episode.cu` still warns on unused sleep helpers. Those warnings were already there. The unused functions stay, because the main binary calls them.

GPU present: RTX 5080, launch 82. Switches unset. One job at a time.

Unset `./build/gputronic_gold run 3`:

```
[LAW] target_z=1.00 Kp=0.550 Ki=0.0800 Kd=0.0000 deadband=0.080 width-actuator two-sided
[CTRL] Gold | target=1.00 Kp=0.550 Ki=0.0800 Kd=0.0000 deadband=0.080 kalman=1 two-sided | cal 1.8s + 4-point table
```

No new-switch line. The launch line is 82 blocks, 2 reserved.

Check gates, commanded 1.5. The `[CHECK] z_mean` line is the gate window. The fifteenth-pass means were gold 1.498, transfer 1.495, episode 1.476.

| Gate | This pass | Fifteenth | Result |
| --- | --- | --- | --- |
| Gold | 1.493, err 0.007, n=55 | 1.498 | dyno PASS, closed loop PASS |
| Transfer | 1.521 | 1.495 | dyno PASS, closed loop PASS |
| Episode | 1.458 | 1.476 | dyno PASS, closed loop PASS |

Transfer's check mean sits further from 1.50 than the fifteenth-pass 1.495. The gate reported `track=OK`. The law numbers were not retuned. The episode `[STATS]` line for the whole capture, including calibration, is `mean_Z=1.4465`. That is a different window from the check.

After the three gates, `nvidia-smi` reported 53 °C, 72.36 W, 98% GPU utilization. The 83 °C stop was not reached.

## Success criteria

- **Ordinal and sixteenth.** Yes. `docs/directives/sixteenth-pass-2026-10-22.md` matches `origin/controller-fixes`. It is superseded as the immediate next work. Its measurement items are deferred, not cancelled.
- **`main` is the source of truth.** Yes once this note is on `main` at landing merge 7e8a957. `379a43e` is an ancestor. The tenth- through fifteenth-pass notes and the four side-branch documents are on that commit. The update of `origin/main` is a regular push. No force-push.
- **Logs.** Yes. `git ls-files logs` is empty, `.gitignore` lists `logs/`, the copy matches 2167 files and 2959455078 bytes, and `docs/LOGS.md` names the path. History was not rewritten.
- **Spelling.** Yes, outside `archive/`, `logs/`, and the historical quotations listed above.
- **`GROK_BOT.md`.** Yes. The current-state section describes this tree. The landing SHA is the same token as in this note.
- **Host check.** Yes. `make host-check` printed `host-check PASS` with `gcc`. The gold binary defines the six law symbols. The law's numbers were not changed.
- **Directives branch.** `controller-fixes-2026-11` was cut at the stamp `4117e4f` (the commit after landing merge `7e8a957`) and fast-forwarded onto this note, so a new directive starts from `main`. `origin/controller-fixes` was not force-pushed.
- **No regressions.** Yes. Unset `[CTRL]` is target 1.00, Kp 0.550, Ki 0.0800, Kd 0.0000, deadband 0.080, with no new-switch line. The three gates passed at commanded 1.5.
- **Standing merge rule restored.** Yes. The approved landing is the one merge onto `main`. The stamp is an ordinary commit. No further merge to `main` is part of this pass.

## What comes next

Do not start these here. They need their own directives. Start from `main`. The landing merge is `7e8a957`. The stamp that recorded it is `4117e4f`.

Open these before writing the eighteenth directive or the simulator.

- The quantitative spec is the Follow-on in `docs/directives/seventeenth-pass-2026-11-28.md`: noise SD about 0.018 to 0.035 near Z 1 and larger at Z 1.5, the 136 ms wave, the 48 ms lag, the 4.7 percent plant step, the 7.9 ms first change and the 24 to 32 ms half change, then in-band share, SM-move count, and settle time. No GPU. The gains stay at Kp 0.55 and Ki 0.08. The transfer check mean of 1.521 in this pass is not a reason to retune.
- The measurements are in `docs/analysis/fifteenth-pass-2026-10-18.md`. Section 1 is the floor noise and the ceiling. Section 3 is the step inside `sms-desc-2` (calibration 46,699,180, opening base 578,669 per SM, closing base 602,128 per SM). Section 4 is the closed-loop 60 s ramp. Section 5 is the dead time on the loads. The 1.2 load and the 60 s ramp protocols are item 5 and item 4 of `docs/directives/fifteenth-pass-2026-10-18.md`: 15 s at 1.0, 30 s at 1.2, 30 s at 1.0, and the 60 s ramp through `loadfile`.
- The traces are `/media/dad/1TB HDD/GPUtronic-logs/2026-10-18_fifteenth-pass/`. A clone without that disk still has them at `379a43e:logs/2026-10-18_fifteenth-pass/`, because history was not rewritten. `docs/LOGS.md` names the store.
- Call `include/gputronic_law.h`. The oracle is `tests/test_gputronic_law.c` and `make host-check`. Do not paste the formulas into a second copy. Z, the sensor selector, and bumpless transfer are still in `control_thread`, so the plant model forms Z and then calls the law.

The eighteenth pass is an offline simulator around the extracted law: the 8 ms window, the measured open-loop noise, the 136 ms wave on the 47 million plant, the 48 ms lag on the 49 million plant, the mid-session plant step, and the dead time from the fifteenth-pass loads. It drives the current law with the 1.2 load step and the 60 s ramp. No GPU.

The nineteenth pass is the redesign the law was unlocked for: hysteresis or a deadband on the commanded count, one decision per rate window, a velocity or incremental form, and an integral time constant on the order of 1 to 2 seconds. Confirm on the 5080 with the same protocols. Record the gains.

After that holds, a sensor pass logs hardware-counter candidates beside `total_work_pulses`, and an actuator pass makes a shed SM yield and measures power, bandwidth, and a co-runner at a held Z.

The sixteenth measurement is still the way to catch the 47 to 49 million plant step. Display blanking in item 2b of that file still needs Ben's written yes. Until then, display state stays read only.

## Notes for the next directive

Read `main`. The pointer commit is `f7806a1`. This section is the commit after that pointer. `origin/controller-fixes` at `29e0547` is the old source. The seventeenth directive file still names tip `fb3405f` and says `02bf0cd` was never pushed. This report is the correction. `test-results/2026-11-29_seventeenth-pass` at `819b3ee` does not contain the pointer or this section.

The eighteenth pass models the law in `src/gputronic_law.c`. The plant forms Z, then calls the law. The current controller ticks every 10 µs and holds the rate between 8 ms windows. One decision per window is the nineteenth pass. The fifteenth closed-loop ramp and the 1.2 load used `GPUTRONIC_ICLAMP_SMS=15`. The compiled clamp is about 3.28 SMs. Those are two plants. The directive says which one the simulator is matching. The 47 to 49 million step has no named cause. The model may schedule that step. It does not invent a mechanism for it.

The transfer check mean of 1.521 passed its gate. It is not a reason to change Kp or Ki. Display blanking still needs Ben's written yes. Dropping the old log blobs from history is a separate decision. A fresh clone still downloads them.
