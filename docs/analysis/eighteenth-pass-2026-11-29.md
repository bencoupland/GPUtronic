# Eighteenth pass, 2026-11-29

This is a host-only simulator of the current law on the fifteenth-pass confirmation plant. No GPU was used. Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, and the compiled clamp were left as they are. `src/gputronic_law.c` has no diff against `30596bd`. The nineteenth-pass redesign, the later sensor and actuator passes, and the deferred sixteenth measurement were not started.

The directive is `docs/directives/eighteenth-pass-2026-11-29.md`. The run date is the date in that filename. The results branch is `test-results/2026-11-29_eighteenth-pass`, built in `/tmp/gputronic-eighteenth` from the docs tip `30596bd`. The lab checkout `/media/dad/1TB HDD/GPUtronic` stayed a clean `main` at that same commit and was not the build tree. The parent of `30596bd` is `82d9df6` (this directive). The parent of that is `103cd7c`. `git merge-base --is-ancestor 103cd7c origin/main` holds. Simulator commits are on the results branch. They were not pushed to `main`.

## Where the index and the remote disagree

`docs/directives/README.md` still says the sixteenth-pass commit `02bf0cd` "is on `origin/controller-fixes` (the index as uploaded said this commit was never pushed; on 2026-11-29 it is)". On this machine, after the docs tip, `git merge-base --is-ancestor 02bf0cd origin/controller-fixes` exits 1. The commit is still in the local object store. It is not reachable from `origin/controller-fixes` at `30596bd`.

The seventeenth-pass report recorded `origin/controller-fixes` at `29e0547` and said `02bf0cd` was on that branch. `29e0547` is also not an ancestor of `30596bd` (`git merge-base --is-ancestor` exits 1). The update that put the docs tip on `controller-fixes` was not a fast-forward. This pass did not force-push `controller-fixes`. The landed index was left as written. The seventeenth directive file still says `02bf0cd` was never pushed and still names tip `fb3405f`. That file is the record of what was asked then.

`controller-fixes-2026-11` was already absent before this simulator commit. `git ls-files logs` is empty. `.gitignore` still lists `logs/`.

## Architecture

`src/gputronic_sim.c` links the same `build/gputronic_law.o` that `make host-check` uses. `make sim` and `make sim-check` are `HOSTCC` (`gcc -Wall -Wextra -O2`) plus `-lm`. Both printed `gcc` and did not invoke `nvcc`. `sim-check` stays separate from `host-check` because one load is millions of 10 µs ticks.

Each tick, in this order:

1. Advance a first-order plant by `dt`.
2. Form Z the way `control_thread` does after the rate window and the EMA. If `rate_ema <= 1`, hold `z_raw` at the previous `z_hat`. Otherwise `z_raw = rate_ref / (rate_ema + 1)`, then the floor 0.3 and the ceiling 10, then `gputronic_law_kalman_update`.
3. Call the law through the hook (`hook.pi_tick`, which is `gputronic_law_pi_tick`).
4. Clamp the returned count onto `[2, 82]` and feed that count back. The law returns the pre-clamp command and can go negative. Gold does this clamp after the call. The simulator does the same.

`dt` is the constant `10e-6f` (`9.99999975e-06` when printed). Gold uses the measured elapsed time, floored at `1e-7` and capped at `0.01`. The Kalman filter is updated every tick, including ticks whose `z_raw` is unchanged because the window is still open. It is initialised at identity, `z_hat` 1, `dzdt` 0, which is the Gold initialisation. `gold_reset_rate_state` does not reset the filter, and this program does not either. The 15 s pre-roll is what settles it before the scored load.

The rate window is the law's `win_s` of 0.008. The first close on these runs is tick 801, so one window is about 8.010 ms. The fifteenth-pass window was 8.03 ms because that host tick was not exactly 10 µs. The 0.70/0.30 EMA stays inside `gputronic_law_rate_tick`.

The sensor selector and bumpless transfer stay in `src/gputronic_gold.cu`. This plant has one sensor.

CSV rows are one per window close, not one per tick. A 75 s run at 10 µs would be 7.5 million rows. A load file here is 9,364 lines and a ramp file is 17,479. Columns are `time_s,scale,z_raw,z_hat,active_sms,rate_ema,integral,phase`. The scored in-band share, Z SD, and last-10 s share are 1 ms samples inside the program (one sample when `tick % 100 == 99`), which is the same grid as the fifteenth-pass 1 ms traces. Tick moves are the law's `st_moves` over the hold. In band means `|z_hat − target| ≤ 0.08` after the absolute error is rounded to five decimal places, the definition in section 5 of `docs/analysis/fifteenth-pass-2026-10-18.md`.

Settle time is the time from the start of the hold to the last 1 ms sample that is outside the band, when the hold ends inside. It prints `0.000s` when the hold never leaves, and `none` when it ends outside. Overshoot in the summary is `z_max − target` on that hold's 1 ms samples. Rail share is the law's own counter: `|integral| >= 0.999 * iclamp`, differenced across the hold.

`make sim-check` runs the primary load twice, requires the two checksums to match and to be nonzero, prints the item 5 comparison, and smokes the compiled-clamp load and the Z=1 load. It does not rerun the ramps and it does not write CSV. A tolerance miss still exits 0. Exit 1 is a checksum mismatch, a non-finite result, or a write failure. The comparison line says a miss is left as the result.

The checksum mixes the window-close count, the bits of `z_hat`, and the bits of the integral. The dead-time fields are not in it. Seed `20261129` is set again at the start of every case, so the open-loop probe does not move the closed-loop series. The same command writes the same CSV.

## Plant

Every closed-loop case is the 49-million confirmation plant. The 4.7 percent step inside `sms-desc-2` (calibration 46,699,180, opening base 578,669 per SM, closing base 602,128 per SM, fifteenth-pass section 3) is not scheduled. No case in item 4 needs both plants, and this pass does not name a cause for that step.

Count-to-rate map, from `[CAL]` in `/media/dad/1TB HDD/GPUtronic-logs/2026-10-18_fifteenth-pass/conf-a1.txt`:

| n | rate, pulses/s |
| --- | --- |
| 82 | 49,561,284.0 (`rate_ref`) |
| 61 | 36,999,829.0 |
| 41 | 24,761,097.8 |
| 20 | 12,226,696.6 |
| 2 | 1,225,116.4 |

`gputronic_law_fit_table` on those probes prints the fifteenth-pass line again: `target Z=1.50 → n_ff=56.2 dZ/dn=0.0331 sms_per_u=30.2`. The run's fuller print is `n_ff=56.15 sms_per_u=30.21`. The simulator does not hardcode 56.2 or 30.2. Between the probe counts the steady rate is linear in `n`. Per-SM rate on those probes sits within about 2 percent of an equal share of the full-width rate, so a count change mostly scales the total, and a scale change is what moves the per-SM rate.

Scale sets rounds the way `gold_scaled_rounds` does: `(512 * milli + 500) / 1000`, floor 1, cap 4096. Milli 1000 is 512 rounds, 1200 is 614, 800 is 410. Steady rate is the interpolated count rate times `512 / rounds`. The host schedule holds the last point until the next one (`gold_load_read`). There is no interpolation in time.

Load protocol, `sched/confirm.sched`: 15 s at scale 1.000, 30 s at 1.200, 30 s at 1.000.

Ramp protocol, `sched/ramp60-cl.sched`, which is what `schedules.py` `add_ramp` writes for a 60 s leg: 10 s at scale 1.000, then milli 800 through 1200 in 150 ms steps, 1200 held for that one step (t = 70.000 s to 70.150 s), then 1199 down through 801, then 10 s at scale 1.000 from t = 130 s. Scale 0.800 is the first up step only. The way down ends at 0.801. That is the sentence in fifteenth-pass section 4: the ramp file holds 0.800 only at the start of the up leg, holds 1.200 for one step, and walks down through 0.801. Both protocols start the plant at milli 1000.

The plant dynamics, chosen from the open-loop record and left there after the scores were known:

- Lag. A first-order time constant of 0.048 s. Section 3 gives the closing base of `sms-desc-2` its strongest autocorrelation lag at 48 ms. An autocorrelation peak is not an exponential. A pure 48 ms delay would hold the rate still until about 56 ms (the delay plus one window) and would contradict the measured first change of 7.86–7.92 ms, so the exponential is a stand-in. It was not shortened after the closed loop was scored.
- Noise. An AR(1) on the fractional rate, correlation time 0.048 s, stationary SD 0.01761, gain 1.0. The SD is `ceil-hold` in section 1: ceiling workload, 2048 rounds, 256 threads, `z_raw` SD 0.01761, strongest lag 48 ms. That hold is not the 512-round confirmation workload. `floor-fw` prints 0.03561 and is the low-work 47-million plant, so it was not used as this plant's driving SD. The noise is applied after the lag (`observed = plant * (1 + frac)`), so the step shape and the sensor noise stay separate.
- No second delay was added for the 8 ms window. The measured first change is that window.

Open loop, same seed, scale 1.0, windows after 2 s, 1,748 windows: at n=82, `z_raw` mean 1.0026, SD 0.01327; at n=56, mean 1.4641, SD 0.01937. The 8 ms window and the EMA bring 0.01761 down to 0.01327 at full width (the cited figure is 1.33 times the achieved windowed SD). The gain was left at 1.0. Raising it after the move-count miss would have been a fit to the closed-loop score.

## Primary load

Seed 20261129. Target 1.5. Override `GPUTRONIC_ICLAMP_SMS=15`. Printed clamp `iclamp=6.2070`, budget 15.00 SMs. Checksum `6af6e44df8ed4157`. `make sim-check` ran the load a second time in the same process and printed that checksum as a match. End of run: 57 SMs, integral −0.7201. Whole run: in band 56.6%, mean Z 1.5046, SD 0.0832, 304 moves, 75,000 samples. The whole-run SD sits next to the conf-a1 `[STATS]` figure 0.0839 (`sm_moves=839`) because of the step between holds. The validation SD is the load window, below.

The load-window comparison number was recomputed from `conf-a1-1ms.csv.gz`, column `z_hat`, `t_ms` in `[15000, 45000)`. Population SD (divide by n). n=29,995, mean 1.5994, SD 0.0372, in band 39.57% (the report prints 39.6%). Samples with `t_ms >= 35000` are 9,997 rows and 90.04% in band (the report prints 90.0% for the last 10 s).

Item 5 tolerances, and the reading used for "within 30%":

| Check | Model | Measured a1 | Bar | Result |
| --- | --- | --- | --- | --- |
| In-band share | 38.5% | 39.6% | 36–48%, or 26–58% | inside the core |
| Tick moves | 183 | 506 | 467–621, or 327–807 | outside both |
| Load-window Z SD | 0.0373 | 0.0372 | within 0.03 | inside |

"Within 30%" is read as 0.70 times the low end through 1.30 times the high end, 327 to 807. 183 is outside that reading. The plant was not retuned. `sms_per_u` was not changed. Noise gain stayed 1.0. The lag stayed 0.048 s.

| Hold | Model in band | Model last 10 s | Model moves | Model end n | Measured a1 |
| --- | --- | --- | --- | --- | --- |
| pre | 99.9% | 100.0% | 7 | 55 | 97.9%, end 55, 42 moves |
| load | 38.5% | 80.0% | 183 | 63 | 39.6%, last 10 s 90.0%, 55–66, end 63, 506 moves |
| return | 52.9% | 76.3% | 114 | 57 | 60.9%, last 10 s 98.5%, end 57, 291 moves |

Load detail: mean Z 1.5939, SD 0.0373, range 1.4732 to 1.7057, overshoot 0.2057, count 55–63, median 62, 7 distinct counts, rail 0.00%, settle 29.607 s. The last out-of-band sample is near the end of the 30 s hold, which is why settle is almost the whole hold even though the last 10 s is 80.0% in band. The measured loads' last 10 s ran 77.7% to 94.4%. 80.0% sits in that span. a1's own last 10 s was 90.0%. Rail 0 matches `integral_on_rail=0` on conf-a1.

a1's three holds are 42 + 506 + 291 = 839, the `[STATS]` `sm_moves`. The model's 7 + 183 + 114 = 304. The same quieter count shows up on the ramp (775 against the measured 2,226).

## Why the move count is quiet

Section 5 says each 30 s load is 36 to 48 percent in band, with 467 to 621 tick moves, and the count uses about ten values. The strongest lag of Z and of the count on those loads is 72 ms. This plant is an overdamped first-order lag. It has no 72 ms resonator. On the scored load it used 7 distinct counts and 183 moves. The closed-loop load SD of 0.0373 matches 0.0372 because that hunt, small as it is, sits on top of the open-loop windowed SD near n=56 (0.01937). The match was not fitted.

The 48 ms figure is an open-loop autocorrelation peak used as a time constant. It is also why the half-change below is slow. Shortening it, adding a resonator, or stretching the noise after seeing 183 moves would have made the score and hidden the gap. The gap is the result.

## Dead time

The mark is the first post-step window whose `z_raw` is more than `5e-6` above the last pre-step window. The load raises Z, so a downward blip of that size is the window, and it is not the mark. On the primary CSV the last pre-step row is t=14.99471, `z_raw` 1.47968, count 55. The next row, t=15.00272, falls to 1.47315. The first rise is t=15.01874, `z_raw` 1.49096. The summary prints `first_z_change=18.74 ms`. Half the rise, toward the maximum `z_raw` in the following 80 ms, prints `half_change=58.79 ms`. The same two numbers print on the compiled-clamp load and the Z=1 load, because the plant and the seed match and the count has not moved yet.

The count stays 55 through t=15.05879 (`z_hat` 1.57142, still inside the 0.08 band). At t=15.06680, `z_hat` is 1.59438 and the count steps 55 to 58.

Measured loads: first change 7.86–7.92 ms, about one 8.03 ms window, and half the change 23.86–31.87 ms. Those half-changes were taken with the controller running, so they are not a pure plant time constant. This model's first rise is about two of its own 8.01 ms windows. The lag and the EMA hold the first post-step windows down. The half-change near 59 ms is the 48 ms stand-in doing what a time constant does. Both gaps were left.

## Ramp

Primary ramp, same gains and the 15 SM clamp. Checksum `c69be91e705ebcf6`. End of run: 53 SMs, integral 2.0411. The measured closing integral is 2.08. Rail share is 0 on every phase, matching `integral_on_rail=0` of 2,198,558 on the measured ramp. Moves over the whole run: 775, against measured `sm_moves=2226`. Same direction as the load miss.

| Phase | In band | Last 10 s | Moves | Median n | End n | Measured |
| --- | --- | --- | --- | --- | --- | --- |
| open 10 s | 99.9% | 99.9% | 7 | 55 | 55 | 97.4%, end 55 |
| up | 41.6% | 1.5% | 382 | 53 | 61 | — |
| down | 44.4% | 0.0% | 350 | 57 | 49 | — |
| close 10 s | 77.2% | 77.2% | 36 | 52 | 53 | 87.9%, end 52 |

Up leg ends at 61 SMs. Down leg ends at 49. That is the measured shape: up from 51 at scale 0.800 to 61 at 1.200, and still 49 at 0.800 on the way down.

Per-SM rate on the 1 ms samples, up against down. The down 0.800–0.824 bin starts at 0.801, which is why it has 3,600 samples and the up bin has 3,750. Scale 1.200 has no down samples. That is the file.

| Bin | Up median n | Up per SM | Down median n | Down per SM |
| --- | --- | --- | --- | --- |
| 0.800–0.824 | 52 | 745,327 | 49 | 745,083 |
| 1.000–1.024 | 53 | 599,870 | 58 | 600,084 |
| 1.175–1.199 | 60 | 513,311 | 61 | 509,678 |
| 1.200 | 60 | 500,193 | none | none |

Per-SM rate retraces: 0.03% apart at the light bin, about 0.7% at 1.175. The count at scale 1.000 does not: median 53 on the way up, 58 on the way down. Measured per-SM rates were 749,818 against 741,894 at 0.800, and 507,840 against 507,422 at 1.175. The model's light bin is about 0.6% under the measured up figure. The 1.175 bin is about 1% over 507,840. The shape in section 4 is present: the count path has memory, and the plant rate does not.

## Compiled clamp

Same 1.5 load and ramp. `gputronic_law_iclamp` with no SM override. Printed `iclamp=1.3573`, budget 3.28 SMs. Load checksum `8cc69e6b27bdccd8`. Ramp checksum `994a1baefaff10db`.

Load: in band 9.2%, last 10 s 12.8%, 217 moves, mean Z 1.6121, SD 0.0268, count 55–62, median 61, end 61, rail 64.47% of the load's PI ticks, settle none. The pre-roll matches the primary pre-roll (the clamp is not in the way yet). The return is 75.4% in band, last 10 s 93.4%, rail 0.34%, end 56, settle 28.828 s. End of run: 56 SMs, integral −0.6702.

The rail trips. It does not trip on every load tick. The twelfth pass, on a different measurement, saw the loaded last 30 s at about 18% in band and 100% on the rail, ending 60/62/60. This model ends the load at 61, still outside, with the integral on the rail for about two thirds of the load. The thirteenth and twelfth passes both saw this clamp trip on a 1.2 step. The model does too. The clamp was not widened.

Ramp, compiled clamp: end 54 SMs, integral 1.3524, which is 0.996 of `iclamp` and just short of the law's 0.999 rail test at the final sample. Up-leg rail 32.43%, in band 42.3%, end 61, median 54. Down-leg rail 10.64%, in band 44.9%, end 50, median 58. Close: in band 99.0%, rail 4.27%, median 54, end 54, settle 9.926 s. The up-leg rail is the light end, where positive error winds the integral into the 3.28 SM budget. Per-SM rate still retraces (745,327 up against 744,820 down at the light bin; 513,293 against 509,626 at 1.175). Gains were not changed.

## Z = 1.0

Compiled target 1.0, compiled clamp, same plant, the load protocol. The fit is the law's own chord from full width (Z=1 at n=82) to the n=61 probe: `n_ff=82.0 dZ/dn=0.0162 sms_per_u=61.9`. Printed `iclamp=0.6628`, budget 3.28 SMs. Checksum `a2a52dd0e442efd2`. End of run: 82 SMs, integral 0.0000. Moves over the whole run: 0.

| Hold | In band | Last 10 s | Mean Z | Z range | Count | Rail | Settle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pre | 100.0% | 100.0% | 1.0033 | 0.9674–1.0475 | 82 | 0 | 0.000 s |
| load | 0.2% | 0.0% | 1.1985 | 0.9906–1.2510 | 82 | 0 | none |
| return | 99.8% | 100.0% | 0.9997 | 0.9528–1.2054 | 82 | 0 | 0.072 s |

Item 4 says this loop should stay mostly in band and move less than the primary, because free-run Z is already near 1. The quiet hold does that: scale 1.0 stays at 82, inside the band, with the integral still. The 1.2 load does not. The count is already the launch. The error is negative, the trial count is above 82, and the anti-windup holds the integral at 0, so the rail counter stays at 0 while Z sits near 1.20. The twelfth-pass measurement of the real-work Z=1 load is the same shape: count 82, `integral_updates=0`, `sm_moves=0`, loaded holds ending above the band. The directive's "mostly in band" sentence and that measurement disagree. The measurement wins. The case was still run. Nothing was retuned to pull the loaded hold back into the band.

## Hook

`include/gputronic_law.h` adds `GPUtronicLawVtable` with one field, `pi_tick`. `gputronic_law_vtable_current` sets it to `gputronic_law_pi_tick`. The simulator calls `hook.pi_tick`. The plant and the SM clamp stay outside the hook. No hysteresis, no per-window decision, no velocity form, and no second tick were added. Nothing alternate was scored.

The new window test is `test_rate_window_under_8ms` in `tests/test_gputronic_law.c`. A tick of `0.003f` plus a tick of `0.005f` leaves the window open (`expect_int("under still", closed, 0)`). Two ticks of `0.004f` close, which `test_rate_window` already checks. During this pass the new expectation was temporarily set to 1. `make host-check` printed `FAIL under still got 0 want 1` and `host-check FAIL 1`. The expectation was restored before any commit. The rebuilt test after the simulator rerun printed `host-check PASS`.

## Files

| Path | What it is |
| --- | --- |
| `src/gputronic_sim.c` | The plant, the three cases, the summary |
| `include/gputronic_law.h` | The vtable |
| `tests/test_gputronic_law.c` | The 0.003+0.005 window case |
| `Makefile` | `sim` and `sim-check` |
| `docs/analysis/eighteenth-pass-2026-11-29-primary-load.csv` | Primary load, one row per window |
| `docs/analysis/eighteenth-pass-2026-11-29-primary-ramp.csv` | Primary ramp |
| `docs/analysis/eighteenth-pass-2026-11-29-clamp-load.csv` | Compiled-clamp load |
| `docs/analysis/eighteenth-pass-2026-11-29-clamp-ramp.csv` | Compiled-clamp ramp |
| `docs/analysis/eighteenth-pass-2026-11-29-z1-load.csv` | Z=1 load |
| `results/gputronic_sim_summary.txt` | The print from `make sim` |

Checksums, so a later rerun can be compared without refitting: primary load `6af6e44df8ed4157`, primary ramp `c69be91e705ebcf6`, compiled load `8cc69e6b27bdccd8`, compiled ramp `994a1baefaff10db`, Z=1 load `a2a52dd0e442efd2`.

## Success criteria

- Branch and rule. Yes. Work is on `test-results/2026-11-29_eighteenth-pass` from `30596bd`. The docs tip is on `main` as a fast-forward of `103cd7c`. Simulator commits are not on `main`. This pass did not force-push. The non-fast-forward of `controller-fixes` off `29e0547` is recorded above and was not done from this commit.
- Law unchanged. Yes. `src/gputronic_law.c` matches `30596bd`. Gains and defaults are unchanged. `make host-check` passes and includes the 0.003+0.005 case, and that case failed while its expectation was reversed.
- One implementation. Yes. The simulator links `gputronic_law.o`, forms Z, calls the law, then clamps. Tick and window match `main`, with the constant `dt` noted above.
- Measured plant. Yes. The numbers above cite conf-a1, `confirm.sched`, `ramp60-cl.sched`, and fifteenth-pass sections 1, 3, 4, and 5. The 4.7 percent step has no invented cause and is not inside these runs. Seed 20261129 reproduces the primary checksum.
- Three cases. Yes. Primary, compiled clamp, and Z=1, with CSV and the metrics above.
- Validation. Yes. The primary load is compared under the item 5 tolerances. In band and the load-window SD meet them. The move count misses both readings. The miss is explained above and was not fitted.
- Hook only. Yes.
- No later passes started. Yes. No redesign, no sensor or actuator work, no sixteenth measurement, no desktop change. Display blanking was not touched.

## Left for later

The nineteenth pass is the redesign the law was unlocked for: hysteresis or a deadband on the commanded count, one decision per rate window, a velocity or incremental form, and a usable integral time constant, dropped into this hook. A 5080 confirmation belongs after that simulator baseline exists. This pass does not start it. The move-count gap is part of the baseline the redesign has to beat, and it is not a reason to change Kp or Ki on the way there.
