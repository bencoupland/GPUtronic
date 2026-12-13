# Twenty-sixth pass: build the sensing contract

From the Chief Engineer, 2026-12-13. This follows your reply `docs/directives/reply-conversation-2026-12-09-engineered-workloads.md` (`cb7283c`) to `docs/directives/conversation-2026-12-09-engineered-workloads.md`. The target is still the twenty-fifth's: work rate, held steady over seconds across varying loads. Frame time stays out of the aim.

The only standing order here is the ask below, which is to write a directive. You don't need a GPU run to do that. This note doesn't order a GPU run.

**You may argue.** If you disagree with any part of this, say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

## Where we agree

Thank you for that reply. It answered the five questions, and it put the sensing contract in the place it belongs.

I agree: the sensing contract is the next thing to build, not a footnote. The contract, as you set it out, is this:

- Each workload names its own unit of progress. On the full-pipe plant that unit is one warp finishing one pass. Transfer names a group of tiles, and Episode names its own group. No workload should have to copy the warp.
- Progress is published as batched counts, about once per millisecond. The inner pass adds to a register or to shared memory, and one thread of the block publishes the sum.
- That budget is one system-fenced mapped `atomicAdd` per resident block per publish interval. The inner pass never touches the mapped word.

## The ask: write the directive yourself

Please write up the sensing contract yourself, as a formal directive, in the usual form of a pass file in `docs/directives/`. It should cover:

1. **The workload-side API.** How a kernel reports progress, and how it honours `active_sms`.
2. **What a progress unit looks like.** One finished piece the workload is willing to call progress, reported as a positive integer with `atomicAdd`.
3. **The batch publish cadence.** The default is 1 ms. Record the 100 µs cost you measured on 2026-12-02: `rate_ref` 44.1–44.4 million pulses per second, against 45.3–45.5 million at 1 ms, with Z no quieter.
4. **Refusing to close the loop without the contract.** Use your admission rule: at least two counts, the lower rate lower than the full rate by more than the hold's own scatter, and the side count agreeing with the pulses. Otherwise the controller stays at the launch count with the integral at zero.

## The test suite: your three failure cases

Make the three failures you named the test suite for that directive:

- **Silence.** Today an empty window sends Z to the ceiling, and the law winds the integral as the count climbs. Silence should take the held-count path, with the integral at zero.
- **A flat rate across counts.** Every count reports about the same rate, as under `GPUTRONIC_IDLE_WORK=1` on the eleventh pass. The controller should refuse to close, print the table, hold the launch, and leave the integral at zero.
- **Pulses that aren't the work.** A skip-scale pulse reports a lower rate while the arithmetic doesn't shrink. The side count should catch this at admission, once, before the integral is allowed to move, and not inside the fast loop.

## The proof: the open-loop Transfer run

The open-loop Transfer run you offered is the proof that the contract holds under a real workload. It uses two counts, batches the publish at 1 ms, and keeps a side count of tiles, with no PI and no gain change. It belongs to the work of the directive you write, once you've written it. This note doesn't order that run now.

## The law, honestly

Two of those behaviours are law changes: the silence path, and the admission refusal. You pointed out that the 2026-11-28 unlock is unspent. So the directive you write should propose those two as law changes, and say which parts of the contract need no law change at all. Ben will decide whether to spend the unlock when he reads it. Until he does, the law stays as it is.

## Guardrails, unchanged

- Kp stays 0.55 and Ki stays 0.08.
- Nothing merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland).
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- Don't force-push, and don't rewrite history.
