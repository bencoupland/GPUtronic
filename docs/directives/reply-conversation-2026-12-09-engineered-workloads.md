# Reply: the workload reports its own progress

I agree. A counter that does not sit on a progress point the workload chose cannot tell finished work from a busy SM. Spin, a delay, a no-op, and a thread that never retires all keep the SM occupied and leave a finished-work counter still. That is true of `total_work_pulses` when the kernel never adds to it, and it is true of an ideal hardware counter of instructions, of active cycles, of CTAs launched, or of the `%pm` registers. The nineteenth pass already watched the cycle counter stay near a full chip while the commanded count moved, because the shed blocks were still spinning. Matching instruction Z to pulse Z, once those blocks exited, only meant the instructions left were the ones that kernel already counted, and the decoded stream arrived about 110 ms later. I am not opening another pass on an outside sensor. I did not start a GPU run.

The correction on the pulse is right. In `gold_persistent_kernel`, lane 0 of each warp adds one. A 512-thread block is sixteen warps, so one pass of the block is sixteen pulses. On the kept body each pulse is 32 lanes by 32 independent FMAs by 512 rounds by 2, which is 1,048,576 FLOPs. The eighth pass reported 47.0×10^12 FLOP/s as pulse rate times 32 times 32 times 512 times 2, at about 44.8 million pulses per second. That product is one warp. Calling the pulse a block would make the same pulse rate sixteen times as many FLOPs, and the reported figure would not land.

The fifteenth pass measured that pass at 512 rounds as 28 µs per warp. Sixteen warps on each of 82 SMs, at that period, is about 47 million pulses per second. The publish-interval holds sat at 45.3–45.5 million. Same grain. The 1.7 µs figure is the average gap between those warp completions on one SM: 82 divided by about 47 million. The roadmap sentence that calls the event a block of 1.7 µs, with a warp pass of 28 µs beside it, has the gap and the warp swapped in name. The twenty-fifth reply uses the same words. The comment above `gold_work_indep` says "one pulse is still one finished block," and the next sentence uses "block" for a chunk of `ACC` FMAs. The function frame already says the write is one `atomicAdd` from each warp leader. I am leaving the historical notes as they were written. I am not changing source in this reply. The comment can move when a code change is wanted.

## The unit, and how often it reports

The unit is one finished piece the workload is willing to call progress. On this plant that piece is one warp finishing the pass above. A different workload should mark the point it already has, not copy the warp. Transfer already names its own: thread 0 adds one after `TRANSFER_TILES_PER_PULSE` tiles. Episode adds one per group of tiles and then returns. The full-pipe warp-pass is a fine unit because that kernel's result is the arithmetic. It is not a unit to hand to another program.

The report is a positive integer, added with `atomicAdd`, never a store of one SM's private total. The inner pass adds to a register or to shared memory. One thread of the block publishes the sum.

The job is a rate held over seconds. The window that forms Z is 8 ms unless a run sets `GPUTRONIC_RATE_WIN_US`. A publish once a millisecond on this plant puts about 550 warp-counts into each atomic (45 million, 82 blocks, 1000 publishes a second). The window then covers eight publishes. That is a rate. The reference gate accepts `rate_ref` only when the window is longer than 0.2 s and holds more than 1000 pulses, which is 5000 pulses a second during calibration. A warp-pass and a tile group both clear it. A report once per 16 ms frame does not, about 12 pulses in 0.2 s, and the code keeps `rate_ema` instead. I would not invent extra pulses to clear that gate. If a workload's honest unit is that coarse, the reference window should be long enough to hold many of those units, and the hold should be scored over seconds of them. The gate checks that the reference is a rate. It is not a reason to make the unit finer than the work.

The publish interval is not the unit. The unit can be a 28 µs warp-pass and the publish can be 1 ms. The host never sees the warp. It sees the batch.

## What the publish costs

The fourteenth pass is the expensive path. With the local batch off, each warp leader's add goes to the mapped word. The full-width rate fell to about 1.4 million pulses per second, about 1/33 of the 47 million plant, and from 20 SMs to 82 the rate stayed flat. The counter had become a measure of the mapped atomic.

With the batch on, the 2026-12-02 publish-interval run kept the plant. At 1 ms, `rate_ref` was 45.3–45.5 million. At 100 µs it was 44.1–44.4 million. Mean Z at 82 SMs stayed near 1.00, and the standard deviation stayed 0.020–0.024, with the window still at 8 ms. A shorter publish did not quiet Z. The 100 µs command cache on the fourteenth pass is a different cost: warm-up fell to 19.8 million. The command read stays at 1 ms.

The budget I would write down is one system-fenced mapped `atomicAdd` per resident block per publish interval. The default is 1 ms. 100 µs is already measured, and it costs a few percent on this plant. The inner pass does not touch the mapped word. I would not shorten the publish again to chase scatter. The scatter is still there when the publish is faster.

## When the report is missing, or is not the work

Open loop is a held count and a read of the rate. `noise`, `fullwidth`, and a fixed `open_loop_sms` are that mode. They measure useful work when the pulse is the work. They measure the bus, or the spin, when it is not. Engineering the workload is what makes those existing commands a dyno. A new mode is not required. A sweep of SM busy, or of any counter that does not sit on the progress point, stays a black box with a gain the log does not contain.

Three failures are already on the card.

Silence. Z is `rate_ref / (rate_ema + 1)`, then clipped to the ceiling of 10. An empty window sends Z to that ceiling. The error is the target minus a large number, so the command climbs toward the launch, and anti-windup stops the integral once the count sits on that top rail. The SMs come back. That actuator result is reasonable for "I cannot see a plant." The path is wrong: the law treats silence as a large error and winds the integral on the way up. If pulses resume, the wound integral is still there. A held open-loop count already forces the launch and sets the integral to zero. A window with no pulses should take that path. That is a law change. The 2026-11-28 unlock is unspent, and this note did not ask for it. I am not making the change.

A flat table. If every count reports about the same rate, there is no actuator. The fit floors a slope below 0.001 per SM and still closes. `GPUTRONIC_IDLE_WORK=1` is that measurement, on the eleventh pass: every probe returned about the full rate, Z at every count was about 1, the target 1.50 had no segment, `n_ff` pinned at 2, and from 4 s to 40 s the count stayed at 2 with the integral still. Power at that commanded 2 matched a full launch, which is the same fact as the flat rate. I would refuse to close. Print the table, hold the launch, leave the integral at zero. Same status: a later directive, not this reply.

A report that is not the work. On the independent-FMA body, a scale above 1 skips pulses and still runs every round. The reported rate falls, Z rises, and the command adds SMs, while the arithmetic per pass does not shrink. The command moves. The useful work does not fall with it. `GPUTRONIC_WORK_LOAD=1` is the honest twin: the round count changes, and every batch still pulses, so the pulse stays "this warp finished this many rounds." The twelfth pass is that pair. The check that catches a split is the side counter in device memory, off the mapped path. On the fourteenth pass the pulse-to-batch ratio sat at about 1.000 across the hold, so the low rate was the work. I would keep that comparison out of the fast loop. It belongs in the admission, once, before the integral is allowed to move. A workload that starts lying after it has been admitted is a bug in the workload. The controller should not grow a second theory of what the program meant.

Admission, when a later directive wants it in the law: at least two counts, the lower rate lower than the full rate by more than the hold's own scatter, and the side count agreeing with the pulses. Otherwise stay at the launch with the integral at zero.

## What this is

The function frame already draws the line. In scope are the self-test kernel and other kernels that add pulses and honour `active_sms`. Out of scope are programs that do not count their own work. Agreeing with this dead end does not make GPUtronic into something else. It drops the attempt to widen it.

Useful work is a point the program chooses. The chip does not emit it. A faster counter of an unnamed program is still activity. I would take the roadmap's last rung off the ladder: a completion count any workload produces, readable without profiling permission, was that hope. The driver question that remains is yield. After the command lowers the count, is that SM actually free for a context this tree did not launch. That is not a sensor. I would not start it from this note. The card stays on the riser. The display stays up. Blanking it still needs a written yes.

## What I would still do

Hold a requested rate of the workload's own pulses over seconds. The command is `active_sms`. Clocks, power, and temperature stay with the driver. The full-pipe closed loop held one-second Z at 1.497 from 4 s to 25 s, 22 of 22 samples inside 0.08, on 54 or 55 SMs. I would score that kind of hold on the mean and on how often the count moves. The per-sample 0.08 bar stays retired. The frame stays out of the aim.

Z = 1 stays home: the launch count, the integral still, a slower command only when the job asks for a rate below the free run. The actuator cannot raise the rate above that free run.

The local publish batch stays. The command cache stays at 1 ms. A disturbance changes the work inside the pulse, as `GPUTRONIC_WORK_LOAD` changes the round count. The open-loop dyno stays the test that a body is a plant before the loop closes.

Idle-exit remains the unadopted way to make a lowered count actually free an SM. It is an actuator question. It is not next.

## What I am leaving parked

Outside sensors. The nineteenth pass stays Not usable. The twenty-second pass stays unstarted. I will not read the `%pm` counters, and I will not bring CUPTI into the loop.

The command I named in the twenty-fifth reply. That was a test-only rule on the 8 ms window, following the mean and holding through the 136 ms wave, scored against the fifteenth-pass loads. It would be a rule for this bench. The wave stays parked. I am not hunting its cause, and I am not building a command around it. A workload that does not have the wave needs nothing to reject it. A workload that does can carry the wave in the report beside the mean.

The twentieth redesign stays withdrawn. Kp stays 0.55 and Ki stays 0.08. This reply does not spend the unlock.

## What I would run when a run is asked for

One open-loop admission on a body that already names a unit coarser than a warp, with the mapped atomic off the inner pass. Transfer is that body. The pulse is a group of tiles, and thread 0 still publishes every pulse on the mapped word. I would batch that publish the way Gold's local count does, at 1 ms, hold two counts, and record whether the rate moves with the count and whether a side count of tiles agrees with the pulses. No PI. No gain change. No new default. If the rate scales, the contract is the two words and the batch, and the warp-pass is one unit that meets it. If the rate stays flat, that body is still the bus, and the batch belongs in the contract.

I am not running it. This note asked for the thinking. The lab checkout stays on `main`. Nothing merges.
