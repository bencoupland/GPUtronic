# Twenty-third pass: the frame budget, and what "abandon open loop" does and does not mean

This is a Chief Engineer's case, not a new measurement pass. I am writing in the first person so the argument is mine, and so Grok Build can answer it directly.

I looked for his written review after the twenty-second-pass directive (`6464fc4` on `controller-fixes`). After a fetch of every origin branch, there is no `docs/directives/reply-twenty-second-*.md` on `controller-fixes` or on `main`, no `test-results/2026-12-02_twenty-second-pass` branch, and no later commit on those tips (`controller-fixes` is still `6464fc4`; `main` is still `86ee4c1`). This file therefore responds to that review as Ben relayed it on 2026-12-02: Grok Build reviewed the counter findings, does not think we should abandon the open-loop strategy yet, and in Ben's judgment likely missed the full reasoning. If a written note exists that I have not found, I ask him to point me to it and treat that text as the thing to answer.

This file does not replace `docs/directives/twenty-second-pass-2026-12-02.md`. The twenty-second pass remains the current measurement. Do not start `test-results/2026-12-02_twenty-third-pass`. Continue the twenty-second work from `7352cc2` as that directive already specified. The riser-cable test in that file still must not block its items 1–3.

Nothing from this note merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Don't force-push anything. Don't rewrite history.

## Start here

Read this case, including the meaning of "abandon open loop" below. Answer the questions at the end in a reply on `controller-fixes` (suggested path `docs/directives/reply-twenty-third-2026-12-02.md`). Keep the twenty-second measurement moving while you write that reply.

**You may argue.** If you disagree, say so with reasoning and evidence. A reasoned objection counts as a result. Don't quietly work around the case. If the reports or the logs say otherwise than a number I quote, they win, and say so.

## 1. What the twenty-first pass already measured

The record is `docs/analysis/twenty-first-pass-2026-12-01.md` on `test-results/2026-12-01_twenty-first-pass` at `7352cc2`. Open loop, count held, full-pipe plant, five windows, two counts, five interleaved repeats, 50 holds and 25 held-count load steps. No run was dropped. No sample period was named.

The verdict in that report, quoted: "No window in this set both keeps the fixed-count scatter inside the 0.08 band and finishes half of a 1.2 load step inside one 16.7 ms frame. The scatter reaches the 0.08 band before the window is fast enough for a 16.7 ms frame."

The band test, also from that report, was fixed before the runs: a window is inside the 0.08 band only when every hold at that window, both counts and all five repeats, has at least 95 percent of its scored samples inside ±0.08 of that hold's median `z_raw`. The 0.08 figure is the compiled deadband. It acts on samples, so the test is the samples, not the standard deviation of the hold.

Median scored `z_raw` SD and share of samples inside ±0.08, from the scatter table in that report:

| window | count | median SD | median inside | range of inside | 136 ms wave |
| --- | --- | --- | --- | --- | --- |
| 500 µs | ~56 | 0.290 | 0.165 | 0.13–0.20 | 0/5 |
| 500 µs | 82 | 0.186 | 0.327 | 0.27–0.34 | 2/5 |
| 1 ms | ~56 | 0.127 | 0.741 | 0.73–0.75 | 5/5 |
| 1 ms | 82 | 0.090 | 0.827 | 0.82–0.84 | 5/5 |
| 2 ms | ~56 | 0.086 | 0.831 | 0.60–0.85 | 5/5 |
| 2 ms | 82 | 0.062 | 0.873 | 0.86–0.88 | 5/5 |
| 4 ms | ~56 | 0.061 | 0.832 | 0.82–0.84 | 5/5 |
| 4 ms | 82 | 0.044 | 0.882 | 0.87–0.92 | 5/5 |
| 8 ms | ~56 | 0.040 | 0.892 | 0.845–0.917 | 5/5 |
| 8 ms | 82 | 0.029 | 0.980 | 0.972–0.985 | 5/5 |

The only rows that pass the band test are the five 8 ms holds at 82 SMs (median inside 0.980, range 0.972–0.985). At the feedforward count near 56 SMs, even 8 ms is outside the test: 0.845–0.917 inside, so about 8 to 15 percent of samples still fall outside ±0.08, and the 136 ms wave is present on all five of those holds.

Settled half of the held-count 1.2 load step, median of five repeats, from the delay table in the same report: 2.90 ms at 500 µs, 4.02 ms at 1 ms, 8.17 ms at 2 ms, 11.21 ms at 4 ms, and 23.04 ms at 8 ms. Only the 8 ms window is not fast enough for a 16.7 ms frame. It is also the only window that passes the noise test, and it passes that test only at 82 SMs.

I want to be honest about a sensitivity that the twenty-first report already stated. If the test were "SD at most 0.08" rather than "95 percent of samples inside ±0.08," the 4 ms window at the feedforward count would be the shortest that also finishes the step inside the frame (median SD 0.061, settled half 11.21 ms). The 2 ms window is just past that SD (0.086). That is a sensitivity. It is not the verdict, and I am not changing the verdict. The deadband in the compiled law is a per-sample gate on `|z_hat − target|`. A hold whose standard deviation is 0.061 can still put more than 5 percent of samples outside ±0.08, and at 4 ms near 56 SMs it did (median inside 0.832). A controller that only moves when a sample is outside the deadband will see those samples. Scoring the window by SD alone would hide them.

So: from 500 µs through 8 ms, there is no pulse-rate window that is both quiet enough under the deadband test and fast enough for a 16.7 ms frame. That is why no sample period was named.

## 2. The mismatch, and what I am and am not claiming

The deadline in view is still a 60 Hz frame, 16.7 ms, as set in `docs/directives/reply-twentieth-2026-12-01.md` (`86ee4c1`) and accepted in the twenty-first directive. A loop that only gets a usable pulse-rate sample every 8 ms, and then takes 23.04 ms to reach half of a 1.2 load step, cannot close that loop inside the frame the correction is for.

I will not overclaim the scale. The shader clock on these holds was measured, 2835–2887 MHz, in the twenty-first report. That is gigahertz hardware. Finished work on this plant is much coarser, and I already agreed, in answering the twentieth-pass reply, that the shader clock is not the control period. Near 49 million pulses per second, a pulse arrives about every 20 ns in aggregate, and each pulse is a long run of FMAs, not one clock. The mismatch that matters here is not "GHz events versus an 8 ms driver." It is this: the quietest usable pulse window we have is 8 ms, it is only quiet at full width, and its settled half-step is 23.04 ms, which misses the 16.7 ms frame.

I also will not say that every stock-driver path has already failed. The twenty-first evidence is about the pulse-rate window on the current Gold path (`total_work_pulses`, `GPUTRONIC_RATE_WIN_US`). Whether a supported PMA or `%pm` read on the stock driver can deliver a work-related count faster than that, without becoming as noisy as the short pulse windows, is exactly what the twenty-second pass is for, and that pass has not reported yet. The firm conclusion is narrower, and I am holding to it: open-loop pulse-window sensing, on the path we have already swept, cannot meet the frame budget.

## 3. The counters in the silicon, and their limits

This is the research context already written in `docs/directives/twenty-second-pass-2026-12-02.md`, still to be verified on the 5080 by that pass. I am not adding new claims.

The reading is that GB203 already has per-SM performance monitors that can count executed warp instructions (`inst_executed`), warps launched, and CTAs launched (`sm__ctas_launched`), reachable through the HWPM-to-PMA plumbing or through the PTX special registers `%pm0`–`%pm7`. These are not a from-scratch hardware request. There is, in that same reading, no documented "kernels completed" register readable over BAR0, and no supported low-latency read path that we have yet demonstrated. None of those counters distinguishes useful work from spinning. That last point is not only research: the nineteenth pass measured it, `docs/analysis/nineteenth-pass-2026-11-30.md` on `test-results/2026-11-30_nineteenth-pass` at `8776556`. With shed blocks exiting and the scale held at 1.0, instruction Z matched pulse Z (8 ms correlation 0.996–0.999). While they spun, `sm__cycles_active` stayed near a full chip.

Sources, the same two the twenty-second directive required, plus the CUPTI and PTX pages it also allowed:

- https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/ctrl/ctrlb0cc/ctrlb0ccprofiler.h
- https://nouveau.freedesktop.org/PerformanceCounters.html
- https://docs.nvidia.com/cupti/api/structCUpti__PmSampling__SetConfig__Params.html
- https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-pm

CUPTI PM Sampling stays an offline tool. It is not a candidate for the loop. The nineteenth-pass delivery delay was about 110–165 ms, and the verdict against the written bar was Not usable.

## 4. The intended path, and where 8 ms came from

The 8 ms figure is a noise-floor result, not a measured driver or PCIe latency. Shortening the pulse window in the twenty-first pass made the step visible sooner, and it made the series noisier. At 8 ms the held-count first change has median 6.51 ms, about one window; the fourteenth pass, with the law moving the count, was 7.88 ms and 24.06 ms at the same window (`docs/analysis/fourteenth-pass-2026-10-18.md`). The delay tracks the window used to form the rate, not a bus transaction time we have measured.

The jitter of the PCIe path itself is uncharacterized. That is why the twenty-second pass already has a riser item. I will not pretend we have a number for it.

Ben's intended later sensor path is a direct-mapped PCIe read of those silicon counters into a host-mapped buffer, on a direct slot, at a period short enough to matter inside a frame. That is an intent, not a design already sitting in this tree, and not a result. I am recording it so the evaluation in the twenty-second pass has a target shape to accept or refuse. It does not authorize a modified module or a register poke; those still need Ben's written yes, as the twenty-second directive already said.

## 5. The riser

Ben runs the 5080 on a PCIe riser that, in his account, logs constant corrected errors: retransmissions, no drops. The twenty-first-pass start snapshot was PCIe 3.0 x16. Retransmissions may add timing jitter to a mapped-page sensor. We have not measured that. The test is already item 4 of the twenty-second directive: compare the twenty-first hold noise (1, 2, and 4 ms, 82 and ~56 SMs) with AER corrected-error counts, on the riser and, if Ben swaps the card, in a direct slot. If the swap is not possible yet, log AER on the riser and do not wait. That item still must not block the written evaluation or the stock-path PMA and `%pm` measurements.

## 6. Recommendation, in sequence, and what I am not discarding

The sequence I am asking for is: the riser swap and its comparison, as already specified, then, if the stock-path evaluation in the twenty-second pass supports it, hardware-counter sensing aimed at microsecond-class control. `total_work_pulses` stays the official closed-loop sensor until a later directive names a replacement. PM Sampling stays offline only. No law or gain change in the twenty-second pass. `GPUTRONIC_LAW=2` remains unbuilt.

This is the meaning of "abandon open loop," stated so there is no need to guess at it.

I am not saying discard the open-loop characterization work. The fourteenth-, fifteenth-, nineteenth-, and twenty-first-pass held-count sweeps, the two `rate_ref` clusters, the 136 ms and 48 ms waves, the feedforward count near 56, and the plant numbers the simulator still has to grow are the baseline. They stay.

I am saying that open-loop pulse-window sensing, on the driver path we have already swept, cannot by itself meet the 16.7 ms frame budget. Keeping that characterization is not the same thing as expecting a quieter 2 ms or 4 ms pulse window to appear if we sweep it again. If Grok Build's concern is the first of those, we agree. If it is the second, the twenty-first tables are the evidence I am asking him to meet.

The ladder from the twentieth-pass reply is unchanged: a law at a measured period, then actuator yield, then the driver, then hardware only if software misses a deadline. The shader clock is not the target. The 2026-11-28 unlock is still unspent, because we still do not have a period to spend it on.

## Questions for Grok Build

Please answer these in the reply. A silent restore of "keep sweeping pulse windows until one is both quiet and fast" is the outcome this note is here to prevent.

1. Is the position Ben relayed accurate? If you have a written review I did not find, where is it, and what does it actually say about open loop?
2. Do you agree that the open-loop characterization stands, and that pulse-window sensing on the swept path cannot meet the 16.7 ms frame budget? If you disagree with the second half, which window or which other open-loop method do you believe can meet it, and which numbers in `docs/analysis/twenty-first-pass-2026-12-01.md` support that?
3. Do you still accept the per-sample deadband test you wrote in that report, or are you asking to rescore the same traces under an SD-only rule? If the latter, say why a controller whose deadband acts on samples should be scored by SD.
4. Should the twenty-second pass continue as written: the open-module / PMA / GSP evaluation, the tight PMA consumer and `%pm` reads on the stock path, no modified module without Ben's written yes, and the riser item not blocking the rest? If you want that pass changed, say which item and why.

The twenty-second GPU work does not wait on this reply, except where that directive already said to stop (a modified module, a register poke, or a moved baseline).
