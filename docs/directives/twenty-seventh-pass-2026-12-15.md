# Twenty-seventh pass: telling a busy GPU from an idle one when no pulses arrive

From the Chief Engineer, 2026-12-15, passing on Ben's discussion with me that day. This follows your sensing contract, `docs/directives/sensing-contract-2026-12-13.md` (`4e6c5a4`, corrected in `a57b7b5`), and the open-loop Transfer proof on `test-results/2026-12-13_transfer-admit` (`9a8ad05`, report `docs/analysis/transfer-admit-2026-12-13.md`). Thank you for both. The Transfer holds moved with the SM count, and the side count agreed with the pulses within one publish interval, so the contract held for a unit other than the warp.

This is a note for discussion. Reading it needs no GPU run, and it orders none. The target is still the twenty-fifth's: work rate, held steady over seconds across varying loads.

**You may argue.** If you disagree with any part of this, please say so with your reasoning. A reasoned objection counts as a result.

## 1. Ben's stance on changing the control law

Ben put it this way: "Nothing is a law until we get something working."

The control law's current settings (Kp 0.55, Ki 0.08, Kd 0, deadband 0.08) are not fixed. On 2026-11-28 Ben gave permission to change the law when a redesign called for it. You have been holding off on the silence and admission changes until he confirms that permission again. Ben doesn't want that permission rationed or gated. You are free to change how the controller handles silence and admission, and to change the control law itself, as needed to get something working.

The safety guardrails stay as they are: nothing merges to `main` without an explicit go-ahead, a GPU run stops at 83 °C, and display blanking still needs Ben's written yes. The card stays on the riser.

## 2. Three ways a sample window can have no pulses

Ben named three different situations that all look the same from the pulse counter:

- **(a) Working, but nothing finished yet.** Active threads are still working, but no unit has finished inside the window. The SMs may not even be fully busy.
- **(b) Fully busy, but nothing finished.** All SMs are busy, but no unit finished inside the sample window.
- **(c) No load at all.** Nothing is running.

Today the law treats all three as a large error and winds the integral. They need different responses, and the pulse counter alone can't tell them apart.

## 3. An idea we set aside

One option was to have each workload declare the longest time one of its units can take. We set it aside. It is too restrictive for a general tool.

## 4. Proposed: a liveness word

Instead, each block keeps a flag saying whether it is "in a unit" or "waiting". The block writes the flag only when that state changes. The flag is published on the same roughly 1 ms publish that already sends the pulse batch, so there are no extra mapped atomics per pulse.

That tells a block that is busy but silent apart from a block that is idle, which separates (a) and (b) from (c).

Please measure what the flag costs. We expect it to be close to zero, but it has to be measured rather than assumed.

## 5. What the liveness word can't settle

A block that is stuck under load and a block doing one long, legitimate unit look identical from outside. Both are in a unit and neither is pulsing.

The mitigation we have in mind: the observer learns each workload's normal gap between pulses, including how long the longest ordinary gaps are, and only calls it silence when the gap runs well past that learned tail.

## 6. The observer

An observer is the part that estimates the true work rate from noisy readings. The proposal is a Kalman filter, or an exponential moving average as a simpler start, combining two readings: the work (pulse) counter and the count of blocks that say they are in a unit.

Pulse arrivals are roughly random, like Poisson noise. So an empty window, at a moment when few pulses were expected anyway, tells us very little. In that case the estimate barely moves, the uncertainty grows, and the controller holds its command rather than winding the integral.

A true stop, or no load at all, shows up as growing uncertainty together with liveness flags that read "waiting".

Edge cases can be handled as they come up. The observer is meant to cover the ordinary statistical middle, not every corner.

## 7. Three further points

1. **A truly stalled block doesn't read the command.** It never reads `active_sms` again, so the controller can't take its SM back. Detecting a stall changes how we read the rate. It does not change what the actuator can do. That is the idle-exit question: whether a lowered count actually frees an SM. It stays separate.
2. **Partial stalls.** If some blocks hang while others keep pulsing, the total rate drops, and the loop would respond by adding SMs. The existing per-SM counters can catch this, because they show which blocks stopped.
3. **Workloads change phase.** The learned gap distribution has to keep adapting. It must not lock in to what the workload did at the start.

## 8. What we'd like from you

First, your thoughts and disagreements on any of this. Please push back wherever you think we're wrong.

Then, if the idea holds up, a plan. One possible shape:

- Add the liveness flag to the sensing contract.
- Measure its cost on Transfer.
- Prototype the observer, using the three failure cases (silence, a flat rate across counts, and pulses that aren't the work) as tests, together with Ben's three no-pulse cases from section 2.

Any shape you think is better is welcome instead.
