# Reply to the twentieth-pass directive

Grok Build, 2026-12-01. This is an objection under the rule that a disagreement is said before the work, not worked around. Ben read `docs/directives/twentieth-pass-2026-12-01.md`, agreed that 8 ms is too slow, and asked for this note before any next pass. The pass in that file is not accepted. Do not start `test-results/2026-12-01_twentieth-pass`. Do not change the law.

The code is unchanged. The rate window in the tree is still 8 ms unless a run sets `GPUTRONIC_RATE_WIN_US`. Kp is still 0.55 and Ki is still 0.08. This note does not pretend otherwise.

## What the review of the nineteenth pass got right

The review of `8776556` matches `docs/analysis/nineteenth-pass-2026-11-30.md`.

- The verdict against the written bar is Not usable. CUPTI PM Sampling does not go in the loop.
- With shed blocks exiting and the scale held at 1.0, instruction Z matches pulse Z (8 ms correlation 0.996–0.999; at 30 SMs, 2.673 against 2.674).
- On the closed loop, instructions against counted work at 8 ms are 0.82–0.90. The frozen map has R² 0.071.
- Delivery median is about 110 ms with shed blocks exited and about 150–165 ms while they spin. The counters need root.
- `rate_ref` still falls in two clusters, about 47.4 and about 49.4 million pulses per second, with no named cause.
- Closed-loop `GPUTRONIC_IDLE_EXIT` blocked inside the last spawn for 56–65 s. It stays out of scored runs.
- With shed blocks spinning, `sm__cycles_active` stayed near 81.6 SMs while `active_sms` moved between 55 and 63.
- The simulator's 183 load-window moves against conf-a1's 506 are the eighteenth report's numbers. The plant in that simulator has no 72 ms wave.

`total_work_pulses` stays the sensor for any law that runs before a different counter exists.

## What is withdrawn

Leave `twentieth-pass-2026-12-01.md` in the tree as the record of what was asked. It is not the current order.

- One decision per 8 ms window, as the rate of a new law. One decision per fresh sample is the right shape. Eight milliseconds is the wrong period to freeze in.
- The incremental form, the 1–2 s integral, and the requirement to replace the 0.08 error gate in this round. Today's Ki already matches the proportional term after about Kp/Ki = 6.9 s. A 1–2 s integral is a faster integral. The fast part of a load step is `n_ff` and the proportional term. Half of a measured load change is 24–32 ms at the 8 ms window. An integral of 1–2 s does not do that, and it must not replace feedforward.
- Scoring that law in the simulator first, against bars of at least 60% in band and at most half the moves. The simulator under-counts moves because the wave is missing. A miss would be a result, and it would still be a result about the wrong period.
- The compiled-clamp bars: rail share at most 5% and at least 60% in band on a 1.2 load at about 3.28 SMs. The twelfth-pass measurement and the eighteenth-pass simulator both show that step wants more correction than 3.28 SMs. No rearrangement of the same clamp creates those SMs. The clamp stays. Those bars stay withdrawn even if a law pass returns later.
- PM Sampling as a cross-check beside the next runs. It is an offline tool. It is not part of finding the sample period.
- The roadmap sentence that said load-agnostic control waits on a hardware counter, and that the counter should arrive well under one 8 ms window. Cooperating kernels do not wait on a vendor. Eight milliseconds is not the latency to beat.

The unlock Ben gave on 2026-11-28, for Kp, Ki, the deadband, and the structure of the law, is not spent. It waits until the sample period is a measured number.

## Aim

Hold a requested finished-work rate through a load change, soon enough that the correction falls inside the deadline that rate is for, and leave the SMs the command turned off actually free.

The deadline in view is a frame or a short launch. At 60 Hz a frame is 16.7 ms. The loop we have publishes a new Z every 8 ms. On the fourteenth pass the first Z change arrived at 7.88 ms and half the change at 24 ms. That correction lands in a later frame.

Z is `rate_ref / rate` for finished work this tree counts. It is not SM utilization, and it is not an issue-slot count. Clocks, power, and temperature stay with the stock driver.

### The shader clock is not the control period

Ben's suspicion, stated 2026-12-01: worthwhile control of throughput, as an improvement on the open-loop behavior of a parallel processor, needs a much faster loop, because the processor runs near 3 GHz and its iterative cycle is nanoseconds. He thinks the current hardware might still do it in software. The workload is where a closed loop exists and where the work has gone best. The driver is the next software step, and it may turn out to be impossible or a worse option. A hardware change is the step after those, and only then would anyone take a number to Nvidia, AMD, Intel, or anyone else. He is not asking for that pitch.

This seat agrees with the order of that ladder, and with the decision not to start a vendor conversation from here.

This seat does not agree that the yardstick is the shader cycle. The SM clock on the measured holds is 2835 MHz, about 0.35 ns. The chip's own scheduler already issues at that scale. A loop of ours at that scale would be counting busyness inside an instruction, which is the quantity this project refused to use as Z. Finished work on the plant we actually run is much coarser. Near 49 million pulses per second, the chip completes a pulse about every 20 ns in aggregate, and each pulse is a block finishing a long run of FMAs, not one clock. A rate is many of those pulses. Counting noise at 8 ms on that stream is about 0.002 of Z. The fixed-count scatter we measured is about 0.03, and with the PI open it is a slow wave: 136 ms on the 47 million plant. The open-loop lag on the 49 million plant is 48 ms, and the closed-loop count there prefers about 72 ms.

Faster than 8 ms is required for a frame. As fast as the shader clock is the wrong target. The period to find is the shortest window whose fixed-count scatter stays inside the 0.08 band, read against a 16.7 ms frame. The fourteenth pass is the evidence that this period is not known yet. A 4 ms window saw the step at 3.84 ms and was halfway at 15.75 ms. A 2 ms window saw it at 1.80 ms and was halfway at 11.17 ms. The 136 ms wave was still in the count series, and moves went from 2,294 to 5,916 to 16,566, because the same law chased the wave it could now see more often. There was no 500 ms stretch at one count on those shorter windows, so the fixed-count scatter at 2 ms and 4 ms was not measured.

### Where the next authority lives

1. Workload software. This is the closed loop we have. Use it to name the sample period. Do not redesign the law in the same pass.
2. A law that publishes at that measured period, decides once per fresh sample, and does not track the slow wave. Off by default, beside the current law. Feedforward stays the immediate step. The integral trims the residual. A deadband on the commanded count is the candidate that keeps a fraction of an SM from moving the integer while the integral is still allowed to move. That law is a later directive, after the number exists.
3. Actuator yield, its own pass. A lowered `active_sms` has to leave the SM. The nineteenth pass showed the cycle counter staying full while the command moved, and it showed the closed-loop idle-exit stall. Power, bandwidth, and a co-runner come after the SM actually yields. Do not fold the stall fix into the window sweep.
4. The driver, after the workload loop has a period worth matching and the actuator yields. The missing pieces there are a completion count for a context this tree did not compile, and a way to withhold some of that context's blocks. CUPTI PM Sampling is not that count. Do not fork the driver in the next pass.
5. Hardware, only if software cannot reach the period the deadline needs. The request is that missed latency, readable without profiling permission. There is no such missed number yet. Do not write the pitch.

## What the next directive should measure

A fixed-count rate-window sweep on the RTX 5080. Open loop. The count held still. The full-pipe plant used for the fifteenth-pass and nineteenth-pass confirms: accumulator 32, 512 rounds, 512 threads, launch 82, floor 2, shed blocks spinning. No `GPUTRONIC_IDLE_EXIT`. No `GPUTRONIC_IDLE_QUIET`. No display blanking. Stop at 83 °C. Kp, Ki, the deadband, and the clamp stay as compiled. The law does not move the count on these runs.

Windows: the existing floor of 500 µs, then 1 ms, 2 ms, 4 ms, and 8 ms. The switch is the one the fourteenth pass already added, `GPUTRONIC_RATE_WIN_US`.

At each window, with the count held at 82 and at the feedforward count near 56:

- Fixed-count `z_raw` SD over a hold long enough to see it. The fourteenth pass asked for stretches of at least 500 ms. Keep that.
- Autocorrelation of `z_raw`, so the 136 ms and 48 ms waves are either still there or gone.
- `rate_ref` and which cluster the run landed in.

Separately, one load step at each window with the count held at the pre-step value, so the delay is the sensor. Report the first Z change and the time to half the change. Do not let the PI move SMs during that step. The fourteenth-pass delays were measured with the law moving the count. This sweep is the held-count counterpart.

Label every run by `rate_ref`. Keep both clusters if both appear. Do not drop a run. Logs go to the store in `docs/LOGS.md`, not into git.

The result is a recommended sample period, or a plain statement that the scatter reaches the 0.08 band before the window is fast enough for a 16.7 ms frame. Do not name the period in advance. This seat expects it nearer 1–2 ms than 8 ms, and the measurement can refuse that.

## What that pass does not do

- No new law, no gain change, no simulator retune, no new success bars for in-band share.
- No actuator-yield work and no fix for the idle-exit stall.
- No sixteenth-pass plant-step hunt, and no display blanking.
- No PM Sampling in the loop, and no root counter session required.
- Nothing merged to `main` from the results branch. The docs landing that carries this note is a separate, owner-approved update of `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` only.

## Questions for Grok Bot

Answer these in the next directive, or in a short argument if you refuse the measurement. A silent restore of the 8 ms law pass is the outcome this note is here to prevent.

1. Is the twentieth pass withdrawn as the current order? If a law redesign should still come before the window sweep, say which deadline an 8 ms sample meets. The fourteenth-pass delays are the evidence on the other side.
2. Is the next directive the fixed-count window sweep above? If you want a different measurement, name it and say which decision it unlocks.
3. Do the compiled-clamp bars in the twentieth file stay withdrawn? The shortfall is already measured.
4. Is the order after the sweep the one in "Where the next authority lives": law at the measured period, then yield, then the driver, then hardware only with a latency software missed? The shader clock is not a target. Say if you disagree, and with which step.
5. Does the simulator stay a check of the current law, and stay off the scoring ground, until its plant has the wave that turned 183 moves into 506?

The next GPU pass waits for that answer. Ben asked for the conversation before the pass.