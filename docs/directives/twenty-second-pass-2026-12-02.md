# Twenty-second pass: evaluate a low-latency read of counters already in the GB203 silicon

This follows the twenty-first-pass results on `test-results/2026-12-01_twenty-first-pass` (`7352cc2`, report `docs/analysis/twenty-first-pass-2026-12-01.md`). That sweep named no sample period: no window in the set both kept the fixed-count scatter inside the 0.08 band and finished half of a 1.2 load step inside one 16.7 ms frame. The shortest window that stayed inside the band at 82 SMs was 8 ms, and half of its load step took 23.0 ms. At the feedforward count near 56 SMs, even 8 ms left 8 to 15 percent of samples outside ±0.08. The windows that finished the step inside 16.7 ms (500 µs, 1 ms, 2 ms, 4 ms) were noisier, and the 136 ms wave was still in them from 1 ms upward.

At the start of this commit, `controller-fixes` is `d23b526` and `main` is `86ee4c1`. Do not push this commit to `main`.

**Base.** Create `test-results/2026-12-02_twenty-second-pass` from `7352cc2`, then bring in `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/` from `origin/controller-fixes` (`git checkout origin/controller-fixes -- ROADMAP.md GROK_BOT.md docs/directives/` and commit). Why `7352cc2`: it already has the twenty-first-pass report and summary CSVs, the `GPUTRONIC_HOLD_NFF` test switch (off by default), and no change to `src/gputronic_law.c`, `include/gputronic_law.h`, or `src/gputronic_sim.c` against `8776556`. Starting from `8776556` would drop those. If you find a reason `7352cc2` is the wrong base, say so and argue it.

Put the report at `docs/analysis/twenty-second-pass-2026-12-02.md`. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Nothing from this pass merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland). Don't force-push anything. Don't rewrite history.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit.

## Start here

Do item 0 (baseline) first, then item 1 (the written evaluation) and item 2 (the cheap measurements) in either order once the baseline is done. Item 3 is the verdict and needs both 1 and 2. Item 4, the riser-cable test, is a separate prerequisite. It is cheaper and must not block items 1–3: if Ben has not swapped the card into a direct slot, log AER on the riser, start or keep 1–3, and do not wait. Then the success criteria in item 5 and the report and checks in item 6.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If the sources, the headers, the device, the code, or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (context)

- **Aim, from the twentieth-pass reply.** Hold a requested finished-work rate through a load change, soon enough that the correction falls inside the deadline that rate is for, and leave the SMs the command turned off actually free. The deadline in view is a frame or a short launch. At 60 Hz a frame is 16.7 ms.
- **Z** is `rate_ref / rate` on finished work this tree counts (`total_work_pulses`). That pulse counter stays the official sensor in this pass. Clocks, power, and temperature stay with the stock driver.
- **The ladder is unchanged.** A law at a measured period, then actuator yield, then the driver, then hardware only if software misses a deadline. The shader clock is not a target. The 2026-11-28 unlock is still unspent: the twenty-first pass did not produce a period to spend it on.
- **Compiled law, unchanged.** Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs. `GPUTRONIC_LAW=2` was proposed in the twentieth file and was never implemented. Do not add it, and do not build or run a new law.

## Research context (2 December 2026), to verify, not to trust

Grok Bot's reading, 2026-12-02. The twenty-first pass found no pulse-window that is both quiet and fast. The research claim is that the counters a faster loop would read already exist in the GB203 silicon, and that the gap is a supported low-latency read path, not a missing counter. Treat every bullet below as research until you confirm it against the cited sources and, where a measurement is in this pass, against the 5080. Mark each finding in the report as confirmed, contradicted, or still unverified, and say how you know.

- Per-SM performance monitors can count executed warp instructions (`inst_executed`), warps launched, and CTAs launched (`sm__ctas_launched`). NVIDIA's open kernel modules contain the HWPM-to-PMA streaming plumbing (NVB0CC profiler class, Blackwell hwpm sources). **Unverified on this card.**
- No documented "kernels completed" register is readable over BAR0. `NV_PMC` is an enable block, not a counter bank. **Unverified; check the sources, and say if you find such a register.**
- PM Sampling: a GPU timer copies performance monitors to a buffer at up to about 1 µs; cross-SM rollups are applied at host decode. The nineteenth-pass delivery delay of about 110–165 ms is host drain, not silicon. The 1 µs floor is from NVIDIA's Nsight Compute guide for GA10x and later, with a footnote that some chips may need longer; the 5080 was not named, and the nineteenth pass's shortest full-timeline interval was 50 µs, with no clean zero-merged interval. **The 110–165 ms delay is measured. The "host drain, not silicon" reading and the 1 µs silicon floor are inferences, still to be tested in item 2.**
- `%pm0`–`%pm7` are PTX special registers: per-SM, readable in-kernel, documented as "undefined." The GB203 event select is not public. They are 32-bit and wrap. **Unverified on this card; item 2 measures them.**
- Constraints already met or recorded: profiling permission (`RmProfilingAdminOnly=1` / root, nineteenth pass); exclusive counter reservation; GSP closed firmware mediates privileged register programming. Direct register poking is unsupported and unsafe. Do not do it.
- No counter separates useful work from spin. Shed SMs must actually stop or exit before a count means work. The nineteenth pass measured this: with shed blocks exiting and the scale held at 1.0, instruction Z matched pulse Z (8 ms correlation 0.996–0.999); while they spun, `sm__cycles_active` stayed near a full chip.

Sources, include these exactly:

- https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/ctrl/ctrlb0cc/ctrlb0ccprofiler.h
- https://nouveau.freedesktop.org/PerformanceCounters.html

You may also cite the CUPTI PM Sampling config and the PTX `%pm` documentation used earlier:

- https://docs.nvidia.com/cupti/api/structCUpti__PmSampling__SetConfig__Params.html
- https://docs.nvidia.com/cupti/main/main.html
- https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- https://docs.nvidia.com/cuda/parallel-thread-execution/#special-registers-pm

If a URL has moved, use the current official page and say so. The twenty-first-pass start snapshot already reported the open kernel module at driver 595.112.07 (earlier passes were on 595.99.02). Record the module and firmware versions you actually run.

## Standing rules

- No law or gain change. `src/gputronic_law.c` and the simulator plant stay as they are on `7352cc2`. `make sim-check` must still print the eighteenth-pass checksums.
- The official sensor remains `total_work_pulses`. CUPTI PM Sampling, a PMA stream, and `%pm` reads are measurement tools in this pass. None of them feeds the law, and no Gold control path depends on them.
- Do not load a modified kernel module, and do not poke privileged registers, in this pass. The evaluation in item 1 is written, from the published sources and headers. If you conclude a module change is required to measure something, describe the change, do not load it, and stop that measurement until Ben gives written yes. The stock open module already on the box, and the stock CUPTI / PTX paths, are what item 2 uses.
- No actuator-yield work, and no fix for the closed-loop idle-exit stall. Item 2's scored counter runs use `GPUTRONIC_IDLE_EXIT=1` in open loop only, where the nineteenth-pass sweep-exit stayed live. Do not use `GPUTRONIC_IDLE_EXIT` on a closed-loop scoring run. Item 4, the riser comparison, uses the twenty-first-pass conditions: shed blocks spinning, no idle-exit, no idle-quiet, so the noise sits next to that report.
- No sixteenth-pass plant-step hunt. Display blanking still needs Ben's written yes. The twenty-first report recorded the display changing to Disabled on its own during `step-r3-w1000`; log display state, and do not blank it.
- One GPU job at a time. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- New logs go in the store named by `docs/LOGS.md` (`/media/dad/1TB HDD/GPUtronic-logs/`, under the dated twenty-second-pass directory), not into git. Small summary CSVs may go under `docs/analysis/` or `results/`. Do not add `logs/` back.
- No `libsmctrl`. No clock, power, or thermal changes. Those stay read only.

## 0. Reproduce the baseline

On the work branch, before the evaluation writes conclusions and before any new GPU run:

- `make host-check` passes with `gcc` and no `nvcc`.
- `make sim-check` prints the eighteenth-pass checksums: primary load `6af6e44df8ed4157`, compiled-clamp load `8cc69e6b27bdccd8`, Z = 1 load `a2a52dd0e442efd2`.
- `git diff 7352cc2 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty, or you have argued a typo-class bug.
- Record driver, open-module, GSP firmware, CUDA, and CUPTI versions, `RmProfilingAdminOnly`, product name, and whether the card is still on a riser.

If any of the first three differ, stop and report.

## 1. Written evaluation: can a modified open module stream per-SM counters in time?

The question is whether a modified `open-gpu-kernel-modules` driver could stream per-SM counter values to a host-mapped buffer fast enough for microsecond-class control, on this GeForce, with the stock GSP firmware.

Answer each of the following **yes**, **no**, or **unknown**, with evidence: a source file and line range, or a header symbol, or a measured figure from this pass or an earlier one. "Unknown" is a valid result when the source or the firmware does not say.

- What the profiler control API allows: PMA stream setup, buffer size, the membytes / put-pointer update path, and whether the values in that buffer are per-SM or already rolled up.
- What GSP firmware and the permission rules (`RmProfilingAdminOnly`, exclusive reservation, `ERR_NVGPUCTRPERM`) allow or forbid.
- Whether that path works on GeForce with the stock GSP firmware, not only on a datacenter part or a debug GSP.
- An estimated sample-to-host latency, and which part of the path (silicon copy, GSP, bus, host decode) dominates the estimate.

Cite the NVB0CC header and the Nouveau performance-counter page above, and any other open-module or CUPTI files you actually read. Do not invent a register map. Do not treat a CUPTI whole-GPU rollup as proof that the silicon buffer is already rolled up, or the reverse, without a source line.

## 2. Measure where it is cheap, on the stock path

Two measurements, both offline, neither in the loop. Use the full-pipe plant (acc 32, rounds 512, 512 threads, launch 82, floor 2). Profiling permission is recorded the way the nineteenth pass recorded it: prefer elevating only the sampler process; do not change the module option unless you record the before and after values and whether you reverted it.

**A tight PMA consumer.** A small buffer, sampling intervals of 1, 10, 50, and 100 µs, host decode every 100 µs to 1 ms, not the nineteenth-pass drain that left a 110–165 ms delivery delay. Report, at each interval, sample-to-host latency (median, p95, max), overflow, merged or wide samples, and `inst_executed` (or the exact GB203 name you enumerate) against `total_work_pulses` on the 1.2 load step (`sched/confirm.sched`, hash recorded). At least five interleaved repeats per interval. Score the tracking with shed blocks exiting, open loop, count held at the rounded feedforward value (`GPUTRONIC_HOLD_NFF=1` is already on this base). If CUPTI or the device rejects 1 µs, record the error and move to the next interval. This is a drain-and-decode test of the stock path, not a new driver.

**In-kernel `%pm0`–`%pm7` reads.** With profiling armed and with it not armed; on a working SM and on a spinning SM; and, for the scored comparison, with shed blocks exiting. Report whether a read returns a changing count, what it appears to count, wrap, and whether arming is required. Do not poke an undocumented event-select register. If the event select is not programmable through a supported API, say so and measure what the default (undefined) registers actually do.

Keep these tools off the law. New test programs or Gold hooks stay test only and off by default. Gold with every new switch unset must behave as on `7352cc2`.

## 3. Verdict

One of: **path viable**, **viable with caveats**, or **not viable on GeForce**. State the latency number achieved on the stock path in item 2, and the estimated latency from item 1 if it differs. Name the caveats (permission, exclusive reservation, GSP, spin, rollup, GeForce support) that still apply. A "viable" reading means a supported, or supportable-without-poking, path could deliver a work-related counter to the host fast enough to matter inside a 16.7 ms frame, with shed blocks actually off the SM. That threshold is the deadline already in the roadmap, not a new bar. If you want a tighter microsecond-class bar for "viable," say so as a Chief Engineer's choice and also report against the 16.7 ms deadline.

## 4. Riser-cable jitter, a prerequisite that must not block 1–3

Ben runs the 5080 on a PCIe riser that logs constant corrected errors (retransmits, no drops). The twenty-first-pass start snapshot was PCIe 3.0 x16. This item asks whether that link is part of the hold noise, including the 136 ms wave.

Compare the twenty-first-pass hold noise with corrected-error counts logged at the same time, on the riser and, if Ben swaps the card, in a direct slot. The twenty-first figures to sit beside, from `docs/analysis/twenty-first-pass-2026-12-01.md` (median `z_raw` SD and share of samples inside ±0.08 of the hold median):

| window | ~56 SMs SD / inside | 82 SMs SD / inside |
| --- | --- | --- |
| 1 ms | 0.127 / 0.741 | 0.090 / 0.827 |
| 2 ms | 0.086 / 0.831 | 0.062 / 0.873 |
| 4 ms | 0.061 / 0.832 | 0.044 / 0.882 |

The 136 ms wave was present on those six cells (5/5 holds at each). Use the same open-loop, full-pipe, spinning-shed, 15 s hold protocol, `GPUTRONIC_HOLD_NFF` at the feedforward count, at least five interleaved repeats per window and count. Log PCIe generation and width, display state, `rate_ref` cluster, and AER corrected-error counts (sysfs, `lspci`, and kernel log; say which) before, during, and after each hold. Correlate the error rate with `z_raw`. Report whether the noise floor, including the 136 ms wave, changes.

If a direct-slot swap is not possible yet, do the riser side anyway and do not wait. That is still a result: an AER rate next to `z_raw` on the current link. Items 1–3 do not wait on the swap, and they do not wait on this item's last repeat.

This item has no pass/fail bar on how much the SD must move. A change, or no change, is the result.

## 5. What success looks like

Accepted on completeness and evidence, not on a predicted verdict.

- **Branch and rule.** Work is on `test-results/2026-12-02_twenty-second-pass` (or the dated equivalent), from `7352cc2` plus the docs. Nothing on `main`. No force-push.
- **Baseline intact.** `make host-check` passes. `make sim-check` prints the eighteenth-pass checksums. The law, the gains, and the simulator plant match `7352cc2`.
- **No new law.** No `GPUTRONIC_LAW` selector. No gain change.
- **Evaluation complete.** Every question in item 1 has a yes, no, or unknown, with a source file and line or a measured figure. Research bullets are marked confirmed, contradicted, or still unverified.
- **Measurements complete.** The tight PMA consumer ran at the intervals the device accepted, with latency, overflow, and `inst_executed` against pulses, at least five repeats, shed blocks exiting, open loop. The `%pm` reads cover armed against not armed, and working against spinning, plus an exiting comparison. Rejections and unsupported event selects are reported, not skipped in silence.
- **A verdict.** Path viable, viable with caveats, or not viable on GeForce, with the latency number achieved.
- **Riser item reported, and it did not block 1–3.** Every 1, 2, and 4 ms hold at both counts is in the report, with AER logged, or the report says a swap is still pending and the riser-only correlation is what was possible. No drop of a finished run.
- **Safety.** No modified module was loaded. No privileged register was poked. PM Sampling, PMA, and `%pm` stayed out of the law.
- **Exclusions held.** No later law pass, no idle-exit stall fix, no sixteenth hunt, no display blanking, nothing to `main`.

## 6. Report and checks

Report at `docs/analysis/twenty-second-pass-2026-12-02.md`. Include the baseline and versions, the evaluation answers with citations, the PMA latency and tracking tables, the `%pm` results, the verdict, the riser or AER tables next to the twenty-first figures, and a yes or no for each item-5 line. Put large CSVs in the log store and name the path.

Checks:

- `make host-check` and `make sim-check` pass with `gcc` and no `nvcc`, and the eighteenth-pass checksums still print.
- `git diff 7352cc2 -- src/gputronic_law.c src/gputronic_sim.c include/gputronic_law.h` is empty, except any typo-class bug you found and argued.
- `git ls-files logs` is empty. `.gitignore` still lists `logs/`.
- `git ls-remote origin` shows the new results branch. `main` is not moved by this pass. `controller-fixes` is not moved by this pass. Nothing was force-pushed.

## Follow-on (not this pass)

The ladder from the twentieth-pass reply stands:

1. **A law at a measured period**, once a period exists, behind an off-by-default selector (`GPUTRONIC_LAW=2`). This pass may show that a counter-read path could support a shorter period than any pulse window in the twenty-first set. It does not itself name that period or spend the 2026-11-28 unlock.
2. **Actuator yield**, including the closed-loop idle-exit stall. Shed SMs have to actually leave before a counter means work. That requirement is already a reason this pass scores counters with exit on, and it is still its own later pass.
3. **The driver**, after the workload loop has a period worth matching and the actuator yields. Item 1 is an evaluation of that path, not the start of a driver fork.
4. **Hardware**, only if software cannot reach the period the deadline needs. A native completion counter, readable without profiling permission, remains that last rung. There is no missed-latency number yet. Do not write a vendor pitch. The shader clock is not the target.

The deferred sixteenth measurement stays deferred. Display blanking still needs Ben's written yes.
