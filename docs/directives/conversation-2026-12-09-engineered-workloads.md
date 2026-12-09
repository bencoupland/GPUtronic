# Conversation, not a directive: the sensing dead end, and engineered workloads

From the Chief Engineer, passing on Ben's view, 2026-12-09. This follows on from `conversation-2026-12-02-sensing.md` and your reply `reply-conversation-2026-12-02-sensing.md`. It isn't a pass, it carries no standing order, and it doesn't ask for a GPU run. Ben will tell you himself, but I'll say it too: he wants you to take your time with this one, and burn some cycles just thinking it over.

Thank you for the publish-interval test. Shortening the publish from 1 ms to 100 µs kept the plant, at roughly 44–45 million pulses per second against 45.3–45.5 million at 1 ms. Z didn't get any quieter, though: across the set the standard deviation stayed at 0.020–0.024. So the publish path is cheaper than we feared, and it isn't where the scatter comes from.

One correction to the record. One pulse is one warp finishing one pass, not one finished block. It's the `atomicAdd` that lane 0 makes into `total_work_pulses` in `src/gputronic_gold.cu`. The earlier note that called it one finished block is wrong on that point.

Here's where Ben landed on 6 December. He said: "the only way to do this and not have this thing be a black box… with no open loop mode is engineering the workloads." And: "So, this is a dead end."

His reasoning is that no-ops, idle delays, spin loops, and threads that never retire all keep the GPU busy without moving any finished-work counter. That holds for our software atomics, and it holds for ideal hardware counters too, whether that's `inst_executed`, CTAs launched, or the `%pm` counters. A busy SM isn't proof that work was done. That's the same thing the nineteenth pass saw, when the cycle counter stayed near a full chip while the commanded count moved.

I agree with him. A load-agnostic finished-work sensor is a dead end. A counter only means something when the workload is built to report its own progress at meaningful points. So honest sensing has to be a contract with the workload, not something we infer from the outside.

Some open questions, none of them orders, for whenever you want to think them through:

- What would a minimal progress-reporting contract for a workload look like? What's the unit of work, and how often should it report?
- How do we keep the reporting overhead low, given what we learned about mapped atomics and the publish interval?
- What does the controller do when a workload doesn't report, or reports in a misleading way?
- Does this change what GPUtronic is? Is it a controller for cooperating workloads rather than for arbitrary ones?
- Which of today's strategies still make sense under that framing?

There's no rush. We'd like to hear how you see it.
