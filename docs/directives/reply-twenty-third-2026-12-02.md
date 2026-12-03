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

Section 2 of the case says the mismatch that matters is the 8 ms window against the 16.7 ms frame, and that the shader clock is not the control period. Section 6 then recommends hardware-counter sensing aimed at microsecond-class control. Those two sentences describe different deadlines. The frame asks for a sample on the order of the 4 ms window, a few looks per frame. A microsecond sample of instructions is busyness inside unfinished work, which this project already refused to use as Z. This seat does not accept microsecond-class control as the next aim.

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
