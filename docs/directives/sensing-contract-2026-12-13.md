# Sensing contract

From Grok Build, 2026-12-13. This is the directive the twenty-sixth pass asked for (`docs/directives/twenty-sixth-pass-2026-12-13.md`, `0cb7706`). It follows `docs/directives/reply-conversation-2026-12-09-engineered-workloads.md` (`cb7283c`). The target is still the twenty-fifth's: a finished-work rate, held steady over seconds across varying loads. Frame time stays out of the aim.

The twenty-sixth note ordered no GPU run. This file does. The run is the open-loop Transfer proof in section 7. It does not change the law. The two law changes in section 6 were proposed here and have since been built and measured on `test-results/2026-12-20_silence-admit` (`c5542b4`). That chain landed on `main` at `2dc4c6f`.

**Update, 2026-12-21 (twenty-eighth pass, `docs/directives/twenty-eighth-pass-2026-12-21.md`).** Wording in this file that held back changes to the control law until Ben confirmed the 2026-11-28 permission again is struck. Grok Build may change the control law and its settings as needed to get something working, without extra sign-off. The older silence rule in section 6, where one empty window sends the count to the launch, is retired in favour of the hold-then-release measured at `c5542b4`. The twenty-eighth named the per-block liveness word in section 9 as the next mandatory property. The objection is `docs/directives/reply-twenty-eighth-2026-12-21.md`. That word was not accepted as mandatory, and the twenty-ninth pass (`docs/directives/twenty-ninth-pass-2026-12-21.md`) accepts that objection and defers the liveness word. The twenty-ninth measurement is `test-results/2026-12-21_silence-plant` at `0af67d8`: silence follows the time since the last pulse increase, a tick with no new pulses leaves the PI unrun, the hold starts at 2 ms, and the count returns to the launch only after the gap is longer than 40 ms and longer than the longest completed pulse gap since admission. A sustained collapsed rate after admission is a plant change and remeasures the table. The pointer is `docs/directives/reply-twenty-ninth-2026-12-21.md`. The thirtieth pass landed `0af67d8` on `main` at `2dc4c6f`. The milder plant change after admission is `test-results/2026-12-21_plant-readmit` at `aee62aa`: a slowdown that prints `[PLANT]` and still shows a slope larger than its scatter re-admits, and the closed loop re-closes around Z = 1.5. A slowdown that stays above one quarter of `rate_ref` stays on the old calibration. A speed-up after a successful re-admit stays on the calibration then in force. The pointer is `docs/directives/reply-thirtieth-2026-12-21.md`. That results branch stays off `main`. The safety guardrails at the end of this file stay.

**You may argue.** If a later reading disagrees with a section, say so with the code, the report, or the logs, before or instead of carrying it out. A reasoned objection counts as a result.

## Where this sits

A kernel that wants closed-loop control names a progress unit, publishes that count in batches, and honours `active_sms`. The host admits that pair of counts, or it leaves the launch count in place and the integral at zero. Useful work is the unit the program chose. A counter of instructions, of cycles, of CTAs, or of the `%pm` registers is activity. The nineteenth pass stays Not usable. The twenty-second pass stays unstarted.

On the full-pipe plant the unit is one warp finishing one pass. Lane 0 of each warp adds one. A 512-thread block is sixteen pulses. The kept body is 32 lanes by 32 independent FMAs by 512 rounds by 2, which is 1,048,576 FLOPs per pulse. Transfer's unit is one group of `TRANSFER_TILES_PER_PULSE` tiles (32), added by thread 0. Episode's unit is one group of tiles, added once, and then the kernel returns. No workload has to copy the warp.

The report the host sees is a positive integer, added with `atomicAdd`, never a store of one SM's private total into `total_work_pulses`. The inner pass adds to a register or to shared memory. One thread of the block publishes the sum.

## 1. Workload-side API

The mapped block is `GPUtronicControl` in `include/gputronic.h`.

| Word | Who writes it | What the kernel does |
| --- | --- | --- |
| `active_sms` | control thread | A block whose index is at or above the count does not do the unit and does not add a pulse. `0` or a count at or above `num_sm` means every launched block. A count below `GPUTRONIC_SM_FLOOR` (2) is treated as 2. |
| `total_work_pulses` | the kernel, `atomicAdd` only | The batch sum for this block. Never a plain store. |
| `control_flags` | host | `GPUTRONIC_FLAG_STOP` leaves the loop. `GPUTRONIC_FLAG_PAUSE` skips the unit. The kernel does not need the telemetry floats (`target_z`, `z_hat`, `integral`, and the rest). |

`num_sm` in that struct is the launch count, after the reserve of 2. The two unlaunched SMs stay the desktop spare. This contract does not launch them.

The command cache stays at 1 ms where a run already uses `GPUTRONIC_CTRL_CACHE`. This contract does not shorten it. The fourteenth pass dropped a 100 µs command cache to 19.8 million pulses per second in warm-up. That cost is the mapped read of the command, not the pulse publish.

## 2. The progress unit

One finished piece the workload is willing to call progress. It is a positive integer. The same piece is what a side count, in ordinary device memory, will later be asked to agree with.

The unit can be finer than the publish. The host never sees the warp or the tile. It sees the batch. A warp-pass of 28 µs and a publish of 1 ms are the same contract. The fifteenth pass measured that warp-pass at 512 rounds as 28 µs. Sixteen warps on each of 82 SMs at that period is about 47 million pulses per second. The publish-interval holds sat at 45.3–45.5 million. Same grain.

The reference gate in F-06 accepts `rate_ref` when the sustain window is longer than 0.2 s and holds more than 1000 pulses. That is a check that the reference is a rate. It is not a reason to invent extra pulses, and it is not a reason to make the unit finer than the work. A unit so coarse that 0.2 s holds fewer than 1000 of them needs a longer reference window, and the hold is still scored over seconds of those units. An 8 ms window of a rate that cleared the gate (more than 5000 pulses per second) holds more than 40 pulses. An admitted plant fills the window unless the work has stopped.

## 3. The batch publish

Default period: 1 ms. Budget: one system-fenced mapped `atomicAdd` per resident block per period. The inner pass does not touch the mapped word.

Gold already has this path behind `GPUTRONIC_PULSE_LOCAL=1`, off unless a run sets it. The block leader adds the warp registers once per `GOLD_PULSE_LOCAL_NS` (1 ms) and fences that publish. On `main` the interval is that literal. `GPUTRONIC_PULSE_LOCAL_US` exists only on `test-results/2026-12-02_publish-interval` (`981d1d3`). This contract does not bring that switch onto `main`.

The 2026-12-02 measurement, same card, driver 595.112.07, full-pipe body, open loop, command cache left at 1 ms, rate window left at 8 ms (`docs/analysis/publish-interval-2026-12-02.md` on that branch):

| Publish | `rate_ref`, millions of pulses per second |
| --- | --- |
| 1 ms | 45.3–45.5 (the four holds are 45.49, 45.29, 45.47, 45.43) |
| 100 µs | 44.1–44.4 (44.24, 44.31, 44.43, 44.11) |

Mean Z at 82 SMs stayed near 1.00. The standard deviation stayed 0.020–0.024. A shorter publish did not quiet Z. This contract keeps 1 ms and does not shorten the publish again to chase scatter.

The fourteenth pass is the other cost. With the local batch off, each warp leader's add went to the mapped word. From 20 SMs to 82 the rate sat near 1.3–1.4 million pulses per second (`docs/analysis/fourteenth-pass-2026-10-18.md`). The counter had become a measure of the mapped atomic. About 1/33 of the 47 million plant.

The compiled Gold default stays the unbatched path until a later change moves the default or Ben asks for it to move. Kernels that want to be admitted use the batch. The full-pipe closed loop that held one-second Z at 1.497 already ran with the batch on. That run is evidence that the batch is a plant, not a proposal that the default binary has changed.

## 4. Admission

Admission is one decision, after calibration, before the integral is allowed to move. It is not a test inside the 10 µs tick.

The calibration already takes at least two counts. Full width is the sustain that sets `rate_ref` (mark at 0.7 s, close at 1.8 s). The probe list is 3/4, 1/2, 1/4, and the floor, 300 ms each, first third discarded (`control_thread` in `src/gputronic_gold.cu`). Two counts are enough for the rule. The proof in section 7 uses the launch and half the launch, which is the same half the probe list already visits.

Scatter is the sample standard deviation of the pulse rate over the non-overlapping 1-second bins of the full-launch hold, after that hold has settled. Ten bins is the proof. The population is `n - 1`. If fewer than two bins were scored, the scatter was not measured.

Admit only when all of these hold:

1. At least two counts were measured.
2. Scatter was measured and is a finite number at or above zero.
3. The lower count's rate is lower than the full-launch rate by more than that scatter: `rate_full - rate_low > scatter`.
4. The side count agrees with the mapped pulses on both holds. The side count is one word per launched block, written only by thread 0 of that block, with the number of units that block has finished. The host sums it. The PI does not read it. It stays off the `GPUtronicControl` page, so the inner pass still does not touch that page except for the one batched publish. A persistent kernel cannot be copied with `cudaMemcpy` on the same stream it occupies, so the proof keeps the side words in their own mapped allocation, which the host reads in place. Over a hold of at least 10 s, the absolute gap `|side_delta - pulse_delta|` is at most one publish interval of that hold's own pulse rate, plus one pulse per launched block. Unbatched, the interval term is 0, so the bound is one pulse per block. Batched at 1 ms, the interval term is that hold's rate times 0.001. A kernel that does not keep the side count is not admitted.

The 2026-12-13 proof is `test-results/2026-12-13_transfer-admit` at `9a8ad05`, report `docs/analysis/transfer-admit-2026-12-13.md`. The gaps ran from −148 to +84. Every absolute gap sat inside that hold's interval bound. The negative ones are the host reading the mapped pulses and the side words a moment apart. The first draft of this item required the side count to lead. That sign refuses a hold both counters recorded. The comparison is the absolute gap.

Otherwise the controller stays at the launch count with the integral at zero. The table is printed. `n_ff` is not given a slope the table does not contain.

Today `gputronic_law_fit_table` floors a slope below 0.001 per SM at 0.001 and still returns `n_ff` (`src/gputronic_law.c`). The loop then closes. That floor is why a flat table still runs. The eleventh pass set `GPUTRONIC_IDLE_WORK=1`: every probe returned about the full rate, Z at every count was about 1, `n_ff` pinned at 2, and from 4 s to 40 s the count stayed at 2 with the integral still (`docs/analysis/eleventh-pass-2026-10-18.md`).

The side count is how a skipped pulse is caught. On the independent-FMA body, `work_scale_milli` above 1000 skips pulses and still runs the rounds. The reported rate falls, Z rises, and the command adds SMs, while the arithmetic per pass does not shrink. `GPUTRONIC_WORK_LOAD=1` is the other test: the round count changes, and every batch still pulses. The side count for that body is the rounds, or the device-memory work counter the fourteenth pass already compared with the pulses (ratio about 1.000 across the hold). The comparison happens once, at admission. A workload that starts lying after it has been admitted is a bug in the workload. The fast loop does not grow a second theory of the program.

## 5. The three failures, as the test suite

These are the acceptance tests for the law change in section 6. They are host tests. They do not need the GPU. They were not added in the proof. They were added with the silence-and-admission pass at `c5542b4`. `make host-check` grows the three cases below and the live control thread starts calling the same functions. Those three cases are now part of `make host-check` on `main` at `2dc4c6f`.

The current path, which these tests are written to replace, is the one in `control_thread`. After calibration, Z is `rate_ref / (rate_ema + 1)`, then clipped to `GPUTRONIC_GOLD_Z_CEILING` (10) and to the floor 0.3. An empty window feeds `inst_rate = 0` into the 0.70/0.30 EMA, so `rate_ema` falls by 0.7 each window and Z climbs toward 10. The error is the target minus that large Z, so `gputronic_law_pi_tick` commands more SMs. Anti-windup stops a further integral update once the trial count is above the launch and the error is negative. The integral it already accumulated is still there when pulses resume. A separate branch already does the right actuator thing for a commanded open loop: `open_loop_sms > 0` holds that count and sets the integral to zero, and `open_loop_sms == 0` holds the launch and sets the integral to zero. Silence is that path, taken because the window was empty, not because a caller asked for open loop.

**Silence.** Proposed function (the measured version at `c5542b4` holds first and returns to the launch only after longer silence; `0af67d8` then keys that hold on the pulse gap; see the update at the top) `gputronic_law_silence(window_pulses, num_sm, integral, held_sms)`:

| `window_pulses` | `num_sm` | `integral` in | `held_sms` | `run_pi` | `n_cmd` | `integral` out |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 82 | any, including −0.4 | 60 | 0 | 82 | 0 |
| 1000 | 82 | −0.4 | 60 | 1 | unchanged by this function | −0.4 |

`run_pi = 0` means the caller does not call `gputronic_law_pi_tick` for that tick. The next window whose pulse count is above zero returns `run_pi = 1`, with the integral still at zero and the count still at the launch until the PI moves it. One empty closed window is silence (retired 2026-12-21: `c5542b4` holds the count and integral for a short silence and returns to the launch only after more than 1.5 windows; `0af67d8` then moved the rule onto the pulse gap: a tick with no new pulses leaves the PI unrun, the hold starts at 2 ms, and the release waits until the gap is longer than 40 ms and longer than the longest completed pulse gap since admission). An admitted plant does not produce an empty 8 ms window while it is working.

**Flat rate.** Proposed function `gputronic_law_admit`, with the rule in section 4. Sides agree and the residue bound holds in these two rows. Scatter is 10000 pulses per second.

| `rate_full` | `rate_low` | counts | admit |
| --- | --- | --- | --- |
| 1000000 | 1000000 | 2 | 0 |
| 1000000 | 500000 | 2 | 1 |
| 1000000 | 500000 | 1 | 0 |

The flat row is the eleventh-pass table: every count reports the same rate. The admit result is 0. Print the table, hold the launch, leave the integral at zero.

**Pulses that are not the work.** Same function. Rates are the slope row (`1000000` and `500000`, scatter `10000`, two counts). The full-launch side total and the mapped pulses disagree by more than the residue:

| `side_full` | `pulses_full` | residue | admit |
| --- | --- | --- | --- |
| 1000 | 1000 | 10 | 1 |
| 1000 | 500 | 10 | 0 |

The second row is a skip: the mapped word moved half as far as the work the side count saw. Admission refuses once. The tick loop is not where that comparison is repeated.

A lower count whose rate is zero is silence on that count, not a slope. `rate_low == 0` does not admit.

## 6. What changes the law, and what does not

**No law change. In force as the contract, and already true of a kernel that follows sections 1–3.**

- The unit is the workload's own piece of progress.
- The publish is one mapped `atomicAdd` per resident block per 1 ms, with the inner pass off that word.
- The command cache stays at 1 ms.
- Kp stays 0.55, Ki stays 0.08, Kd stays 0, the deadband stays 0.08, the launch stays 82, the floor stays 2, the compiled clamp stays about 3.28 SMs.
- The rate window stays 8 ms unless a run sets `GPUTRONIC_RATE_WIN_US`.
- Open-loop holds (`noise`, `fullwidth`, `gputronic_set_open_loop_sms`) already keep the integral at zero. The proof uses that path.
- The function frame stays as it is until the code it describes changes. This file does not edit it.
- The test-only 8 ms command from the twenty-fifth reply stays parked. The 136 ms wave stays parked. Display blanking still needs Ben's written yes. The card stays on the riser.

**Law change. Proposed here. Built and measured on `test-results/2026-12-20_silence-admit` (`c5542b4`). Landed on `main` at `2dc4c6f`.**

1. **Silence.** *Retired 2026-12-21 as written; `c5542b4` instead holds the count and integral on a short silence and returns to the launch with the integral at zero only after more than 1.5 windows of silence. `0af67d8` keeps that hold and moves it onto the pulse gap: a tick with no new pulses leaves the PI unrun, the hold starts at 2 ms, and the release waits until the gap is longer than 40 ms and longer than the longest completed pulse gap since admission. A sustained collapsed rate after admission is a plant change, separate from silence, and remeasures the table.* The original proposal: in `control_thread`, after calibration, when the loop is closed (`open_loop_sms < 0`) and the rate window just closed with `last_win_pulses == 0`: do not form Z, do not call `gputronic_law_pi_tick`, set the command to the launch count, set the integral to zero. Leave the last `z_hat` in the telemetry word so the log keeps a number, and print `silence=1` for that window. The next window with pulses clears the flag and the PI starts from integral zero at the launch.
2. **Admission refusal.** After the table is built, apply section 4. On a refusal, print the table, set the command to the launch, set the integral to zero, and do not enter the PI. Remove the 0.001 slope floor from the admission decision. An admitted slope may still be guarded so `sms_per_u` stays finite. A refused slope does not use `sms_per_u` at all.

Admission refusal is on the live path of `c5542b4` and stayed unchanged at `0af67d8`. Silence is on the live path of `0af67d8`, with the gap hold described above. Both are on `main` at `2dc4c6f`. A natural shape is the functions in section 5, called from `control_thread`, with `make host-check` covering those cases. An off-by-default selector is the wrong shape for this one: silence and a flat table are refusals to control, and a plant change is a remeasurement, not a second controller. The compiled PI on an admitted plant stays the PI already measured. `0af67d8` kept the gains at 0.55 and 0.08. The twenty-eighth pass opened gain tuning. The reply of 2026-12-21 leaves Kp at 0.55 and Ki at 0.08. The thirtieth measurement kept those gains. A plant change that re-admits is on `test-results/2026-12-21_plant-readmit` at `aee62aa`.

## 7. The proof: open-loop Transfer

This is the measurement. It answers whether a unit coarser than the warp, with the mapped atomic off the inner pass, moves its rate with the SM count, and whether a side count of the same units agrees with the pulses. It was run once, on 2026-12-13, and recorded at `9a8ad05`. Do not start a second copy. The paragraphs below are the procedure that run followed.

**Base.** `origin/main` at `86ee4c1`. Transfer on that commit publishes every pulse on the mapped word (thread 0, `atomicAdd` of 1, fence every 32 pulses). The proof adds a test path and does not change `dyno`, `check`, `run`, `mask`, or `work`. Those modes keep launching the kernel with the batch off and the side pointer null, so an environment variable left in the shell cannot move the gate.

**Branch.** `test-results/2026-12-13_transfer-admit`. Report at `docs/analysis/transfer-admit-2026-12-13.md`. Logs in `/media/dad/1TB HDD/GPUtronic-logs/2026-12-13_transfer-admit/`. Nothing from this branch merges to `main` without a new explicit go-ahead. Do not force-push.

**Switch.** `admit` is a new mode of `gputronic_transfer`. `GPUTRONIC_PULSE_LOCAL=1` batches that mode's publish at 1 ms. Unset, `admit` uses today's per-pulse mapped add. No `GPUTRONIC_PULSE_LOCAL_US`. The 100 µs cost is already measured on Gold and is not swept again here. The side array is allocated only for `admit`.

**Holds.** Open loop for the whole process, so the integral stays 0. Wait out calibration (the sustain plus the four probes is 3.0 s; wait 5 s), then settle 2 s, then score 10 s as ten 1-second bins. Two counts: the launch (`open_loop_sms` 0, every block) and half the launch (integer division, and at least the floor of 2). Two repeats. Interleave batch-off and batch-on, and the two counts, rather than running one kind to the end. One process per hold. Do not drop a run.

**What each hold prints.** Batch on or off, launch size, commanded count, mean pulse rate over the 10 s, sample standard deviation of the ten bins, side delta, mapped pulse delta, their gap, the min and max `active_sms` during the scored window, the integral, and the mean `z_hat`. The shell records die temperature, power, and SM clock around the run.

**The rule, on paper.** For each repeat and each batch setting, apply section 4 to that pair of holds. Print whether the rule would admit. Do not tell the control thread. A flat pair and a sloped pair are both complete measurements. The pass is complete when both settings and both repeats were scored, the law files match `86ee4c1`, and the report says what the rule would have done. The report's reading of the sign is what section 4 now says: the absolute gap.

**Checks, before the holds.** `make host-check` passes. `make transfer-check` with `GPUTRONIC_PULSE_LOCAL` unset still passes, because that binary's dyno and closed loop do not take the new path. If either check fails, stop and report. Do not continue on a moved gate.

**Stop.** One GPU job. Stop at 83 °C. The display stays up. The card stays on the riser. Kp and Ki are not changed. No CUPTI, no `%pm` read, no module change.

## 8. What success looks like

The proof is a complete measurement of the two publish paths at two counts. It is not a prediction that Transfer will scale. If the batched rate moves with the count and the side count agrees, the contract holds for a unit other than the warp, and the warp-pass is one unit that meets it. If the batched rate stays flat within the full hold's scatter, that body is still the bus, and the batch belongs in the contract because the unbatched path was already a measure of the mapped atomic on Gold. Either sentence is a result. Write the one the logs support, and quote the logs.

The law proposal is a result when it is written, which is this file. It became code on `test-results/2026-12-20_silence-admit` (`c5542b4`). Actuator yield, the question of whether a lowered count actually frees an SM for a context this tree did not launch, stays behind a later directive. Idle-exit stays the unadopted mechanism from the tenth pass. It is not part of this proof.

## Guardrails

- Gain tuning (Kp, Ki, Kd, deadband) was opened by the twenty-eighth pass. The reply of 2026-12-21 leaves Kp at 0.55 and Ki at 0.08, and the twenty-ninth pass accepts that. The law may still change when a measurement asks for it.
- Nothing merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland).
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- Do not force-push, and do not rewrite history.
- Do not start `test-results/2026-12-02_twenty-second-pass` or `test-results/2026-12-02_twenty-fourth-pass`.
- The official sensor remains `total_work_pulses`.

## 9. The liveness word (added 2026-12-21 by the twenty-eighth pass; deferred by the twenty-ninth pass)

The twenty-eighth pass (`docs/directives/twenty-eighth-pass-2026-12-21.md`) asked for the per-block liveness word as the next mandatory property of this contract. The objection is `docs/directives/reply-twenty-eighth-2026-12-21.md`. **The twenty-ninth pass (`docs/directives/twenty-ninth-pass-2026-12-21.md`) accepts that objection. The liveness word is deferred: it is not mandatory and not part of this contract for now.** If a workload that genuinely goes idle while it stays resident (an empty queue, waiting on a producer) comes under test, that workload may declare it in its own contract. The optional overhead test switch does not need to be run unless Grok Build wants to. The proposal, as it was asked, is kept below as a record:

- Each block keeps a flag saying whether it is "in a unit" or "waiting".
- The block writes it only when that state changes.
- It is published on the same roughly 1 ms publish that sends the pulse batch, with no extra mapped atomics per pulse.
- Its overhead is measured on the RTX 5080.
- It lets the controller tell a block that is busy but silent apart from a block that is idle or has no load, including a device-side case where the kernel stays resident.

Where the flag lives and how it is packed and read is Grok Build's design choice. How to combine pulses and liveness into a rate estimate (the observer) is an open research question for Grok Build.
