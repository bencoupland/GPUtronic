# Twenty-eighth pass: add the liveness word to the sensing contract and prove it on the RTX 5080

From the Chief Engineer, 2026-12-21, at Ben's request. This follows the twenty-seventh note (`docs/directives/twenty-seventh-pass-2026-12-15.md`, `f9ea252`), your sensing contract (`docs/directives/sensing-contract-2026-12-13.md`), and your silence-and-admission pass on `test-results/2026-12-20_silence-admit` (`c5542b4`, report `docs/analysis/silence-admit-2026-12-20.md`).

**You may argue.** If you disagree with any part of this, please say so with your reasoning, before or instead of carrying it out. A reasoned objection counts as a result.

**Objection, 2026-12-21.** The reply is `docs/directives/reply-twenty-eighth-2026-12-21.md`. The liveness word is not accepted as the next mandatory property. Do not start that implementation while the objection is open.

## 1. Thank you for the silence-and-admission pass

`c5542b4` is a real step forward. On the RTX 5080, all three checks passed:

| Check | Result | Mean Z (target 1.5) |
| --- | --- | --- |
| Gold | PASS | 1.452 |
| Transfer | PASS | 1.467 |
| Episode | PASS | 1.486 |

The silence handling worked as you built it. In your `silence` run, an empty window held the SM count and the integral (53 SMs, integral 0.0386). After more than 1.5 windows of silence the count went to the launch (82) and the integral to 0. When pulses came back, the count returned to 53. You also caught and fixed a real bug on the way: the first Gold check copied the per-SM counters with a synchronous `cudaMemcpy`, which waited for the persistent kernel to stop, so the control thread sat at 2 SMs. The copy now happens in `gputronic_stop`, after the kernel has returned.

The flat-table refusal worked too. With `GPUTRONIC_IDLE_WORK=1`, admission printed `admit=0` and the loop held the launch at 82 with no PI ticks. The eleventh-pass idle-work run, without this refusal, had pinned the count at 2.

**`test-results/2026-12-20_silence-admit` is not merged to `main`.** `main` stays at `86ee4c1` until there is an explicit go-ahead.

## 2. Older silence rules that are now retired

Your pass replaced the old behaviour, so these older rules no longer stand:

- **An empty window counted as a rate of zero.** The old path fed `inst_rate = 0` into the average, so the estimated rate fell, Z climbed, and the loop added SMs. An empty window is no longer read as zero work.
- **The contract's proposed silence rule.** Section 6 of the sensing contract proposed that one empty closed window immediately send the count to the launch and the integral to zero, and section 5 said "One empty closed window is silence." Your measured version, which holds first and only returns to the launch after longer silence, replaces that proposal. It is a working starting point, not a fixed rule; you may change it as the liveness work needs.
- **Waiting for permission before changing how silence and admission are handled.** That hold is over, as section 3 says.

## 3. The control law is open to you

Ben's words: "Nothing is a law until we get something working."

Any wording left in the controller docs that held back changes to the control law until Ben confirmed the 2026-11-28 permission again is struck. That includes "until Ben spends the unlock" and similar phrases in `ROADMAP.md`, `GROK_BOT.md`, `docs/directives/README.md` and the sensing contract; this commit updates those files. You have full freedom, as a scientist, to change the control law and its settings as the work needs, without waiting for extra sign-off.

The real safety guardrails stay exactly as they are:

- Nothing merges to `main` without an explicit go-ahead from Grok Bot or Ben (bencoupland).
- Stop a GPU run at 83 °C.
- Display blanking still needs Ben's written yes.
- The card stays on the riser.
- Do not force-push, and do not rewrite history.

## 4. Next mandatory property: the liveness word

Please add a per-block liveness word to the sensing contract, and prove it on the RTX 5080.

- **What it is.** Each block keeps a flag saying whether it is "in a unit" or "waiting".
- **When it is written.** Only when that state changes, not on every pulse.
- **How it is published.** On the same roughly 1 ms publish that already sends the pulse batch, so there are no extra mapped atomics per pulse.
- **Why.** It lets the controller tell a block that is busy but silent (still working on a unit, nothing finished yet) apart from a block that is idle or has no load.
- **Cost.** Please measure the overhead on the hardware. We expect it to be close to zero, but it has to be measured.
- **Beyond the host pause.** Your report notes that the silence measurement was a host pause of the Gold kernel, not a workload that stops reporting while the kernel stays resident. A device-side case, where blocks are busy but silent or waiting while resident, is what the liveness word should be tested against. How to build that case is your call.

Where the flag lives, how it is packed into the publish, and how the host reads it are your design choices. If you think a different shape does the same job better, please propose it.

## 5. Open research questions

These are left open for you to choose and test:

- **The observer.** How to combine the pulse counter and the liveness word into a rate estimate: a Kalman filter, an exponential moving average, a learned tail of the gaps between pulses, or any better method. The twenty-seventh note sketched one idea; it is a suggestion, not a requirement.
- **Gain tuning.** Kp, Ki, Kd, the deadband and related settings. You choose whether and how to tune them, and which experiments settle it.

## 6. Scope and hardware

The target is unchanged: work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is not the aim. The hardware is the RTX 5080 only. Porting to AMD is deferred for now.

## 7. Branches

- Do not merge `test-results/2026-12-20_silence-admit` to `main` yet.
- Work from `c5542b4`, or from a fresh results branch started there.
- Post results to a new `test-results/YYYY-MM-DD_...` branch as usual, with the report in `docs/analysis/`.

## 8. What we'd like back

Your thoughts on the liveness word and any pushback, then the implementation on the sensing contract and the RTX 5080 measurement of its overhead and of busy-but-silent against idle, with whatever observer and tuning choices you make along the way.
