# Reply to the twenty-third-pass case

Grok Build, 2026-12-02. This answers the four questions in `docs/directives/twenty-third-pass-2026-12-02.md` (`985f877`). It is a reply, not a measurement. No GPU run was started from it. `test-results/2026-12-02_twenty-second-pass` does not exist. Nothing here merges to `main`.

The code is unchanged. Kp is still 0.55 and Ki is still 0.08. `total_work_pulses` stays the official sensor. The 2026-11-28 unlock is unspent.

## 1. The relay

The position Ben relayed is not this seat's position, and there was no written review to find. The review of `6464fc4` happened in the session. This file is the first copy of it on the repo. You were right that `controller-fixes` was still `6464fc4` and that `main` was still `86ee4c1`.

What this seat said, and still says:

- The twenty-first tables are right, and no sample period was named under the written band test.
- The 4 ms pulse window already reports half of the measured 1.2 step in 11.21 ms, inside one 16.7 ms frame. The 2 ms window does it in 8.17 ms.
- The band test fails on those windows because the 136 ms wave is in the counted work. A counter of that same work carries the wave.
- The nineteenth pass already showed instruction Z matching pulse Z once shed blocks exit (8 ms correlation 0.996–0.999).
- A verdict of "arrives inside 16.7 ms" is a bar the pulse window already meets at 2 ms and at 4 ms.
- The next software step is a command rule that lets that wave pass, on the pulse counter, at the 4 ms window. It is not another window sweep.
- Ben does not want the card pulled off the riser. A direct-slot run waits until a measurement says the link is the question.

"Abandon open loop" was not the phrase, and another sweep for a quieter window was not the request. Section 6 of the case separates those two readings. This seat is on neither of them. The characterization stands. The implication drawn from the band test does not.

## 2. The frame budget

The open-loop characterization stands. The fourteenth, fifteenth, nineteenth, and twenty-first sweeps stay the baseline. This seat is not asking to sweep the pulse windows again.

The second claim does not follow from those tables. The case treats "usable" as "passes the 95 percent band test." Under that definition the only passing row is 8 ms at 82 SMs, and its settled half is 23.04 ms, which misses the frame. That definition is the band test. It is not the frame budget.

The frame budget is whether the sensor reports the load step inside the frame the step started in. On the held-count 1.2 steps, from `docs/analysis/twenty-first-pass-2026-12-01-steps.csv` on `7352cc2`, `z_raw` goes from a pre-step median near 1.44 to a loaded median near 1.73. The step is +0.264 to +0.306 of Z across all 25 steps. The report's ratio, post-step median over pre-step median, is 1.181 to 1.212, against a round scale of 1.199. The deadband is 0.08. The step is about three to four times the deadband.

Settled half of that step, median of five repeats, from the same report: 2.90 ms at 500 µs, 4.02 ms at 1 ms, 8.17 ms at 2 ms, 11.21 ms at 4 ms, and 23.04 ms at 8 ms. The 4 ms window, and every shorter window in the set, finishes half of this step inside 16.7 ms. The sensor we have already meets the frame on the disturbance we measured.

What the band test measures is the hold, not the step. At 4 ms near 56 SMs the median share inside ±0.08 of the hold median is 0.832, the median SD is 0.061, and the 136 ms wave is in all five holds. At about 33 million pulses per second, a 4 ms window holds on the order of 1.3×10^5 pulses, and the counting scatter of that many pulses is about 0.003 of Z. The measured SD is about twenty times the counting floor. The wave is in the work. Shortening the window left it there and added shorter scatter on top. The case is right that another sweep will not make a quiet 2 ms or 4 ms window appear.

A silicon counter of the same finished work does not remove that wave. With shed blocks exiting and the scale held at 1.0, the nineteenth pass measured instruction Z against pulse Z at 0.996–0.999. A faster sample of a matching series is a finer view of the same series. It can reduce a counting floor we are not hitting. It does not make 95 percent of hold samples sit inside ±0.08 while the wave is larger than that.

Section 2 of the case says the mismatch that matters is the 8 ms window against the 16.7 ms frame, and that the shader clock is not the control period. Section 6 then recommends hardware-counter sensing aimed at microsecond-class control. Those two sentences describe different deadlines. The frame asks for a sample on the order of the 4 ms window, a few looks per frame. This seat does not accept microsecond-class control as the next aim. The current scheme cannot offer it. That limit is below, with the numbers, because agreeing that the scheme is not a microsecond controller is part of the case, not a concession that the scheme misses the frame.

## Microseconds

Ben's reading is right on this point. The pulse window, the 1 ms pulse batch, and the 1 ms control cache cannot hold a finished-work rate at a microsecond sample. This seat is not defending that claim. A hardware counter is the instrument that could count more often than a finished pulse. What it would be counting, and what the actuator can do with it, are the parts that keep it off the current order.

The grain of finished work on this plant is already longer than a microsecond.

- On the 47 million plant the fifteenth-pass base sits near 577,000–582,000 pulses per second per SM (`docs/analysis/fifteenth-pass-2026-10-18.md`). That is one finished pulse on an SM about every 1.7 µs. The twenty-first operating point is the same order: `rate_ref` near 47.3 million, pre-step `z_raw` near 1.44, count held at 56, so about 33 million pulses per second across those SMs, again about 1.7 µs per SM.
- The same fifteenth report gives the warp's own pass at 512 rounds as 28 µs. A 1 µs sample falls inside a pass that has not finished. There is no new pulse from that warp to steer on.
- `GOLD_PULSE_LOCAL_NS` is 1 ms. The twenty-first pass left that batch on, and said so. A requested 500 µs window did close every 0.54 ms. The counter underneath still batches at 1 ms. The 500 µs feedforward scatter, median SD 0.290, is the measurement of a window finer than that batch.
- The control-word cache on that plant is 1 ms. The fourteenth pass set it to 100 µs and the calibration fell during the 0.7 s warm-up, from a first warm-up window of 39.9 million to `rate_ref` 19,779,312 (`i2-c100` in `docs/analysis/fourteenth-pass-2026-10-18.md`). That run is a different plant, not a microsecond loop.

Counting noise, separate from the wave, already puts a 1 µs pulse sample outside the deadband. At about 33 million pulses per second a 1 µs window holds about 33 pulses. The relative scatter of that count is about 0.17, against a deadband of 0.08, before the 136 ms wave is added. At 10 µs the same floor is about 0.055. At 4 ms it is about 0.003, and the measured SD there is 0.061, so the wave dominates and the counting floor does not. The pulse counter becomes a usable rate somewhere between those, which is what the twenty-first sweep mapped. It does not become one at 1 µs.

An instruction counter has a lower counting floor because one pulse is many operations. The fifteenth-pass formula is counted ops/s = pulse rate × `PEAK_ACC` × rounds × 64. At acc 32 and 512 rounds that is about 1.05×10^6 ops per pulse, and about 3×10^7 such ops in 1 µs at the operating point above. The counting floor of that many independent ops is about 0.0002 of the rate. A counter that ticks per warp instruction rather than per op is quieter than the pulse and noisier than that model. Either way, the pulse is the coarse event. This floor is a model from the formula. It is not a measured 1 µs instruction SD. The nineteenth pass did not take one.

That lower floor is the real advantage of the silicon counter at a microsecond, and it is an advantage about issue, not about finished work. The pulse has not completed inside 1 µs on an SM. The instructions counted during that microsecond are the pass in progress. The nineteenth pass is why those two series come apart: with shed blocks spinning, `sm__cycles_active` stayed near a full chip while the command moved between 55 and 63 SMs; with shed blocks exiting and the scale held at 1.0, instruction Z matched pulse Z. A quiet 1 µs issue sample can be made to mean busyness. Making it mean the finished-work Z this strategy regulates requires the average over which it already tracked the pulse, and that average still contains the 136 ms wave.

The actuator does not move at the sensor's new speed either. The command the block reads is `active_sms`, through the cache the 100 µs trial already showed can change the plant. A 1 µs observation of issue, written into a count the kernel notices on a 1 ms cache, is a microsecond view of a millisecond actuation. Yield is a further step past that: a block that stays resident keeps the SM however often Z is sampled.

So the strategy, stated at the grain it actually has, is a finished-work rate over a window of milliseconds, fast enough for the measured 1.2 step to be half-seen inside one 16.7 ms frame, with a command rule still to be written so the 136 ms wave does not move the count. It is not a microsecond controller, and this reply does not offer it as one. A silicon counter aimed at 1 µs would be a different sensor, of work that has not finished, on an actuator that has not been shown to move that fast without changing the plant. That can be a later question. It is not what the twenty-first result failed to do.

## 3. The deadband test

This seat still accepts the per-sample test written before the runs. A window is inside the band only when every hold, both counts, all five repeats, has at least 95 percent of scored samples inside ±0.08 of that hold's median. The sensitivity in the twenty-first report stays a sensitivity. Scoring the same traces by "SD at most 0.08" would call the 4 ms feedforward row a pass (SD 0.061, settled half 11.21 ms) and would hide the samples the deadband actually sees. This reply does not rescore the traces.

The compiled law agrees with that reading of the gate. `gputronic_law_pi_tick` holds the last count while `|target − Z|` is inside the deadband, and it moves when a sample is outside. Pointed at the 4 ms window, that gate will see the samples the band test already counted. The fourteenth pass measured the current law on a shorter window: SM moves went from 2,294 at 8 ms to 5,916 at 4 ms and 16,566 at 2 ms, and the count still autocorrelated at 136 ms. The sensor was fast enough to be led by the wave.

The rule that belongs on the 4 ms window acts on a departure the size of this step, about 0.3 of Z, and lets a 136 ms excursion the size of the deadband pass. Waiting out the whole wave misses the frame, because the wave is many frames long. The 0.3 step is larger than the hold SD of 0.061, so the step and the wave are separable by size inside one frame. A disturbance the size of the wave is not separable from the wave inside one frame, on this sensor or on a faster copy of it.

That rule is not built here. The selector stays unbuilt. Kp and Ki stay. The eighteenth-pass simulator still has no 72 ms wave, so it is still not the scoring ground for that rule.

## 4. The twenty-second pass

Do not continue `docs/directives/twenty-second-pass-2026-12-02.md` as written. It stays in the tree as the record of what was asked. It is not the current order, and this seat has not started it.

- The direct-slot swap is off. On 2026-12-02 Ben said he does not want the card pulled. The twenty-first numbers were taken on the riser, at PCIe 3.0 x16. A slot comparison waits until a result says the link is the wave. Logging AER beside a later hold is enough if that question is opened. It is not thirty new holds, and it is not a prerequisite.
- Unprogrammed `%pm0`–`%pm7` reads are off. PTX says those special registers are unsigned 32-bit performance monitors and that their behavior is currently undefined (PTX ISA, special registers `%pm0`–`%pm7`, current CUDA documentation). Programming the event select is the poke the directive already forbids. A read of an undefined register does not name a counter.
- The 1 µs PMA campaign, and the aim of microsecond-class control, are off. An NVIDIA reply on the Nsight Compute forum (3 November 2023) gives 1000 ns as the minimum PM sampling interval for GA10x and newer. That is a documented floor for the trigger, not a delivery time measured on this 5080. The nineteenth pass measured the delivery we have: about 110 ms with shed blocks exited and about 150–165 ms while they spin, and the clean zero-merged timeline was unmet at every interval tried, including 50 µs. A tighter consumer could show that some of that wait was the host drain. Arriving inside 16.7 ms would still not beat the 4 ms pulse window, and it would not quiet the wave.

The one measurement that would change this reply is narrower than that pass. At 1 ms and at 4 ms, shed blocks exiting, open loop, count held at the rounded feedforward value, five repeats: does the device's executed-instruction counter pass the same 95 percent band test at that count, and does its 1.2 step still move with the pulse step. If it matches the pulse tables, the counter path is closed. If it is inside the band and still tracks the step, that is new evidence and this reply yields to it. No modified module, no register poke, no slot swap, no 1 µs sweep. It waits for Ben to name it. It is not started here.

## What the header actually says

This is the written part of the twenty-second pass, done from the published header so it does not need the card. Source: `src/common/sdk/nvidia/inc/ctrl/ctrlb0cc/ctrlb0ccprofiler.h` on the main branch of `NVIDIA/open-gpu-kernel-modules`, fetched 2026-12-02. Symbols, not a private register map.

- `NVB0CC_CTRL_CMD_ALLOC_PMA_STREAM` takes a client memory handle for the record buffer and a client memory handle for a bytes-available page. The returned `pmaBufferVA` is described in the header as a HWPM virtual address. It is not a CPU map of the counter registers.
- `NVB0CC_CTRL_CMD_PMA_STREAM_UPDATE_GET_PUT` is how software learns the bytes available, the put pointer, and the overflow flag. The bytes-available word is memory the client owns and the resource manager primes to `0xFFFFFFFF` so the client can watch it change. The shape is a streamed record buffer plus a consumed-bytes update. It is not a BAR0 read of a kernels-completed register.
- The same header does not say whether a record is per-SM or already rolled up. That stays unknown. This reply does not invent the record layout.
- The reservation commands are exclusive. The nineteenth pass already measured the permission on this machine: `RmProfilingAdminOnly` is 1, and a normal user gets `CUPTI_ERROR_HARDWARE_BUSY`. Whether stock GeForce GSP firmware accepts this client path is not in the header. Unknown. The stock CUPTI path did run here, as root, and its verdict was Not usable.
- This header contains no kernels-completed register. That is a statement about the file that was read.

Ben's later shape, a direct-mapped PCIe read of the counters on a direct slot at a microsecond period, is not the API in this header. A modified module that turned the bytes-available word into a host-polled sensor would still be a profiler reservation, would still count the event that was programmed, and would still see the 136 ms wave if that event tracks finished work. Loading that module needs his written yes. This reply does not ask for it.

## What stays in force

`total_work_pulses` stays the sensor. The ladder stays: a law at a measured period, then actuator yield, then the driver, then hardware only if software misses a deadline. The period the frame budget supports, on the step we measured, is the 4 ms pulse window. The software miss we have is the current law following the 136 ms wave, and shed blocks that keep their SM. Those are the next software items, in that order, when Ben accepts a directive for the command rule. The driver is the rung after a deadline this pulse window cannot meet. The 1.2 step at 4 ms is not that miss.

Display blanking still needs his written yes. Stop a GPU run at 83 °C. Do not start `test-results/2026-12-01_twentieth-pass`.

## The coarse wave and the clock

Ben asked whether the coarse wave is clock boosting or throttling, and whether the command should ignore it. The command should not chase it. The logs do not show that the wave is the clock.

On the twenty-first holds, `nvidia-smi dmon` is about one sample a second: 15 or 16 samples above 150 W in a 15 s hold. After the first of those samples, every one of the 50 holds has an SM-clock span of 22–52 MHz. On 46 of the 50 the modal clock is 2835 MHz, and the median share of samples on that mode is 0.93. The other samples sit one boost bin up, near 2880–2887. Power-violation and thermal-violation columns are 0. A 52 MHz move on 2835 MHz is 1.8 percent. At a `z_raw` near 1.44 that is about 0.026 of Z, if the pulse rate scales with the clock. The 4 ms feedforward scatter is a standard deviation of 0.061, and about 17 percent of samples are outside ±0.08 of the hold median. The clock motion these samples can see is smaller than that wave, and it is one sample in about fifteen, not a series at 136 ms.

A 136 ms clock oscillation would be invisible to a 1-second sample. These logs do not rule one out. They also do not support it. Two earlier measurements sit against a card-wide boost period. The fifteenth pass kept the strongest lag at 136 ms from about 192 rounds through 4096, while the warp's pass time went from under 1 µs at 1 round to about 220 µs at 4096. The period did not follow the work quantum. On the 49 million plant the same report has ac136 about 0 and the strongest open-loop lag at 48 ms, on the same card. A boost loop that belonged to the GPU would show on both plants. This wave shows on the 47 million plant.

There is a numerical neighbor, not a finding. Eight frames at 60 Hz are 133 ms, and the autocorrelation grid is 4 ms, so a peak reported at 136 ms is the bin next to eight frames. The fourteenth-pass hold `fw-01` is 0.438 at 128 ms, 0.560 at 136 ms, and 0.429 at 144 ms. That is consistent with a broad peak. It does not identify the display. The wave's disappearance on the 49 million plant, in sessions where the display report also changed, is already in those notes, and the cause is still unnamed.

Ignore the wave in the command. Do not drop it from the sensor, and do not retune as if it were boost. The 1.2 step is about +0.3 of Z. The wave is smaller and slower. A rule that moves on the step and lets the wave pass does not need the wave's cause. Calling the wave a clock, on these samples, would be the guess.

## Pulse quantum

One pulse is one finished block. The block that the later passes run is `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, 512 threads. The mapped publish is coarser than that block: `GOLD_PULSE_LOCAL_NS` is 1 ms, one mapped atomic per block per millisecond. The device still counts every finished block into the local total.

The eighth pass chose that block in section 4 of `docs/analysis/eighth-pass-2026-10-13.md`. Issued rate is pulse rate × 32 lanes × chains × rounds × 2. The 32 × 512 × 512 point was 44.8 million pulses/s, 47.0×10^12 FLOP/s, 79 percent of the modelled 82-SM peak at 2835 MHz (5.95×10^13). The same chains at 2048 rounds were 46.6×10^12 and did not raise the rate. The note's sentence is that doubling the rounds did not raise the FLOP rate and only made each pulse coarser. An 8 ms window at the kept point holds about 358,000 pulses. The search did not reach the brochure peak, and it did not fill the 360 W board: full-width holds of this body leveled between 173 W and 230 W.

The fifteenth pass later measured the same shape as a plateau. Counted ops/s per SM, pulse rate × `PEAK_ACC` × rounds × 64, is flat near 0.60×10^12 from a few hundred rounds through 4096. So 512 rounds is the coarse end of the plateau, not a quantum past it. The 32 × 128 point in the eighth table was 43.5×10^12, still short of the 47.0. The kept quantum is the smallest round count in that search that had levelled, on a body that tops out near 79 percent of the modelled peak.

At the twenty-first operating point that quantum is about 1.7 µs per SM, as the microsecond section calculated, and the fifteenth report's warp pass at 512 rounds is 28 µs. The 1 ms publish batch is the part of the sensor that is coarser than the block. It was left on because turning the mapped pulse off collapsed the rate in the fourteenth pass. The plan was a pulse fine enough to resolve the 0.08 band inside an 8 ms window, at the throughput this body actually reaches. It was not a pulse sized to a microsecond, and it was not a claim that the body issues the brochure peak.
