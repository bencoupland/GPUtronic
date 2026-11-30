# Nineteenth pass: characterize a load-agnostic Z sensor from CUPTI PM Sampling on the RTX 5080

This follows the eighteenth-pass results on `test-results/2026-11-29_eighteenth-pass` (`e8f4083`, report `docs/analysis/eighteenth-pass-2026-11-29.md`). `main` is the docs tip `30596bd`. The directives branch is `controller-fixes`, which is `30596bd` plus this directive.

**Ordinal decision.** This is the nineteenth pass. The controller redesign that `ROADMAP.md` listed as the nineteenth pass moves later. Ben chose to characterize the sensor first: before the law is redesigned around a signal, find out whether a signal every workload produces is good enough to design around. The redesign, the actuator-yield pass, and the deferred sixteenth measurement get their own directives.

Create `test-results/2026-11-29_nineteenth-pass` from `e8f4083`, so the simulator and the window test are on the work branch. Then bring in `ROADMAP.md` and `docs/directives/` from `origin/controller-fixes` (`git checkout origin/controller-fixes -- ROADMAP.md docs/directives/` and commit). Do not merge `controller-fixes` into `main`. Put the report at `docs/analysis/nineteenth-pass-2026-11-29.md`. If you run on a later date, use that date in the branch, the log directory, and the report name, and say so. Nothing from this pass merges to `main` without a new explicit go-ahead from Grok Bot or the owner (bencoupland).

This is a read-only sensor pass on the real 5080 (GB203, `sm_120`). The PM Sampling signal is logged beside the existing Z. It does not feed the law. Do not change `src/gputronic_law.c`, the gains, or the compiled defaults. Do not redesign the law.

Commits are by `bencoupland <59298259+bencoupland@users.noreply.github.com>`. Set the author before the first commit. Don't rewrite earlier commits. Don't force-push anything.

## Start here

Do item 0 (permission and inventory) first, then item 1 (the sampler), then item 2 (the sampling ceiling), then item 3 (the Z schema and references), then item 4 (tracking runs), then item 5 (the spin comparison), then item 6 (the memory-bound kernel), then the success criteria in item 9 and the report and checks in item 10. Items 7 and 8 are notes, not work, except the one check in item 8.

**You may argue.** If you disagree with a directive, say so in the report with your reasoning and evidence, before or instead of carrying it out. A reasoned objection counts as a result. Don't quietly work around a directive. The readings below are Grok Bot's. If NVIDIA's headers, the device's metric list, the code, or the logs say otherwise, they win, and say so.

## How GPUtronic is meant to work (context)

- **Vision.** Deterministic, load-agnostic control of aggregate throughput for parallel processors, like closed-loop fuel injection, inspired by field-oriented control. Success, for later passes, is Z held tightly in band and fast recovery under varying loads.
- **The sensor decides load-agnostic.** Today Z comes from GPUtronic's own `total_work_pulses`, so only cooperating kernels can be controlled. This pass asks whether hardware counters the stock driver already exposes can stand in for that count on any workload. It is the lambda-sensor question from `ROADMAP.md`.
- **Z = 1.0 is the compiled default.** Z 1.5 is an explicit margin mode. The clamp is a guardrail. The stock driver owns thermal and power.
- **Compiled defaults stay** Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs, 10 µs tick, 8 ms rate window, 0.70/0.30 EMA.

## What Grok Bot found in NVIDIA's documentation (to check, not to trust)

These come from Grok Bot's reading on 2026-11-29. None of them has been measured on this card.

- **PM Sampling** is CUPTI's periodic sampler of device-wide performance-monitor counters (the `cuptiPmSampling*` API; Nsight Compute and Nsight Systems use the same hardware). It samples continuously between start and stop. It is not tied to kernel ranges, which matters because Gold's kernel is persistent. Confirm that on the device.
- **Rate.** The Nsight Compute profiling guide lists a minimum sampling interval of ">= 1000 ns" (1 µs) for GA10x and later, with the footnote "For some chips or configurations, the minimum sampling interval may be higher." Nothing names the RTX 5080 or GB20x. CUPTI's PM Sampling config documents no minimum. Its defaults are a 10 µs interval and a 512 MiB hardware buffer, and its documented failure modes are buffer overflow (use a larger buffer or a longer interval) and samples merged under hardware back-pressure (Nsight Compute reports these as `profiler__pmsampler_merged_samples`). Nsight Systems' 200 kHz cap on `--gpu-metrics-frequency` is a limit of that tool's command line, not of the GPU or the driver.
- **Scope.** Each sample is one snapshot of the whole GPU. Every configured metric is rolled up across all SMs as a sum, average, max, or min. It is one stream per device, not per SM and not per CUDA core. The docs show no per-SM values in PM Sampling. That fits GPUtronic's aim, which is aggregate throughput. Per-SM attribution is not expected from this pass. If the device does offer per-SM or per-GPC instances, record that and stop there.
- **Permission.** On a stock Linux driver, reading these counters as a normal user fails with `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES` / `ERR_NVGPUCTRPERM` while `RmProfilingAdminOnly` is 1 in `/proc/driver/nvidia/params`.
- **Spin.** No hardware counter can tell useful work from a spin loop. Gold's shed blocks spin, so they issue instructions and keep SMs active. Item 5 measures how much that contaminates the signal.

## Standing rules

- The law, gains, and defaults are unchanged. The PM signal is logged, not used to steer.
- Do not instrument the workload to build the sensor. The sensor is the PM Sampling stream only. `total_work_pulses`, and the T11 op tally where noted, are the ground-truth reference the sensor is scored against. They are not part of the sensor.
- No driver changes beyond enabling profiling permission the way NVIDIA documents it (item 0). No custom drivers, no driver patching, no `libsmctrl`, no clock, power, or thermal changes. Clock, power, and temperature stay read only.
- Any new code is test only and off by default: the sampler program, any in-process hook, the item 5 sleep switch, and the item 6 kernel. Gold with every new switch unset must behave exactly as on `e8f4083`.
- Metric names come from the device. Enumerate them on the 5080 with CUPTI's metric enumeration (or `ncu --query-metrics --chip <chip>` and `ncu --query-metrics-mode suffix`) and record the exact names, rollups, and the chip string. Do not take names from this directive. For example, an `sm__inst_executed`-type metric for instructions, an `sm__cycles_active`-type metric for SM busy, and a `dram__bytes`-type metric for memory traffic are the kinds to look for. Confirm each on the device, and say which ones PM Sampling accepts (not every profiler metric is a PM Sampling metric) and whether the chosen set fits in one pass.
- One GPU job at a time. Stop any run at 83 °C.
- No number that isn't measured in this pass or already in the repo, quoted from its file.
- New logs go in the store named by `docs/LOGS.md` (`/media/dad/1TB HDD/GPUtronic-logs/`, under the dated nineteenth-pass directory), not into git. Small summary CSVs may go under `docs/analysis/` or `results/`. Do not add `logs/` back.
- Display blanking still needs Ben's written yes and is out of scope.

## 0. Profiling permission and inventory

Record, before you change anything:

- Driver version, CUDA toolkit and CUPTI versions, `nvidia-smi -q` product name and VBIOS, and the CUPTI or Nsight chip name for this card.
- The value of `RmProfilingAdminOnly` in `/proc/driver/nvidia/params`.
- The exact error a normal-user PM Sampling start returns, if it fails.

Then get permission the documented way and record which way you used. Prefer running only the sampler process with elevated rights (`sudo` or `CAP_SYS_ADMIN`), which changes nothing on the system. If you need the module option instead (`NVreg_RestrictProfilingToAdminUsers=0`, per NVIDIA's ERR_NVGPUCTRPERM page), record the file you changed, the before and after values, and whether you reverted it at the end. That is a recorded setup step, not something to bypass or hide. Do not change anything else in the driver configuration.

## 1. The sampler

Add a host-side PM Sampling reader, built against the toolkit's CUPTI, with its own make target (suggested `make pmsample`). It records, per sample: the GPU timestamp, every configured metric value, and the sampler's status flags. It writes to the log store.

Say which shape you chose and why:

- **Out of process (preferred if CUPTI allows it).** A separate program observes the device while an unmodified workload runs. That is the load-agnostic case in its plainest form.
- **In process.** A test hook in the Gold host, behind a switch such as `GPUTRONIC_PM_SAMPLE=1`, off by default. The kernel code is not touched.

Align PM timestamps with Gold's control-cycle log and the per-tick file. Say how (for example GPU `%globaltimer` against the PM timestamp) and measure the alignment error. Also measure the delivery delay: the time from a sample's timestamp to when the host has decoded it. For a control loop, that delay matters as much as the sampling interval.

## 2. The sampling ceiling on the 5080

Find the shortest PM Sampling interval that runs cleanly under load. Run on the primary load (item 4 settings, the 1.2 load step) with the item 3 metric set.

- Sweep the interval: 100, 50, 20, 10, 5, 2, and 1 µs. Try below 1 µs only if the API accepts it, and record the error if it doesn't.
- At each interval, record the overflow status, the merged-sample count (`profiler__pmsampler_merged_samples` or the CUPTI equivalent), samples delivered against samples expected, the timestamp spacing (mean, SD, max gap), the hardware buffer size, and the counter-data size.
- Host decode throughput: samples decoded per second and CPU time per batch.
- Sampler overhead on the workload: the `total_work_pulses` rate with the sampler on against off, on the same schedule, with the item 4 repeat count.
- The ceiling is the shortest interval with overflow 0 and zero merged samples in every repeat. If a larger buffer moves it, say by how much. Report it plainly even if it is far above 1 µs.

## 3. The Z schema and references

Keep the current convention: `Z = rate_ref / rate`. Z of 1 is the reference. Z above 1 means throughput below the reference, which is deviation from the reference because of bottlenecks or stalls. Ben frames the reference as the peak-throughput reference.

Build two component Zs from the PM stream, per window:

- `Z_inst = R_inst_ref / R_inst`, from the instructions-issued rate.
- `Z_mem = R_mem_ref / R_mem`, from the memory-traffic rate.

Log the SM-busy signal beside them as a third trace. Report whether it only echoes the commanded SM count, which Grok Bot expects while shed blocks spin.

References must be measured, not invented. For each reference, record how it was obtained: workload, SM count, scale, window, duration, and the value. Do it two ways and report Z under both:

- **Calibrated.** A full-width calibration run on the same workload, a sustained window, not a peak, the way Gold sets `rate_ref` (`src/gputronic_gold.cu`, "rate_ref from a sustained full-speed window, not a peak").
- **Device peak.** One reference per component for the device, measured once: instructions issued on the fifteenth-pass counted-FMA ceiling workload (53.19 TFLOPS counted, fifteenth-pass report), and memory traffic on the item 6 kernel at full width. A load-agnostic sensor cannot calibrate on every workload, so this is the one that matters for the aim.

Form the window rate the way Gold does: the same 8 ms window, the 0.70/0.30 EMA, and the same divide guard. Report raw and smoothed. Report both component Zs and any combination you consider (for example the smaller of the two, as "closest to its own peak"), with the reasoning. Do not pick a final combination law in this pass.

## 4. Tracking runs

The question is whether aggregate PM signals track completions tightly enough to be treated as a load-agnostic work sensor, not a loose proxy.

**Ground truth.** Score against two references, both already in the tree:

- **Completions:** the `total_work_pulses` rate.
- **Counted work:** completions times work per pulse. On the confirmation workload the real-work load changes rounds per pulse (512 at scale 1.0, 614 at 1.2, `docs/analysis/twelfth-pass-2026-10-18.md`), so at a fixed SM count an instruction counter should follow counted work, not completions. The T11 op tally (`GPUTRONIC_SM_ACCUM=1`) gives counted work directly. Use it in its own repeat set, because its mapped writes may themselves show up in the memory signal, and say whether they do.

Report which of the two each PM signal tracks. If instructions track counted work and not completions, that is a result about what the sensor measures, not a miss to fit away.

**Workloads and schedules.**

- The 1.2 load step, `sched/confirm.sched`: 15 s at scale 1.0, 30 s at 1.2, 30 s at 1.0.
- The 60 s ramp, `sched/ramp60-cl.sched`.
- Both files are at `logs/2026-10-18_fifteenth-pass/sched/` in the log store, or at `379a43e:logs/2026-10-18_fifteenth-pass/sched/` in git. Record each file's hash.
- At least one memory-bound kernel (item 6).
- Settings: the eighteenth-pass primary case, so the results sit beside the fifteenth and eighteenth passes: base workload acc 32, rounds 512, 512 threads, `GPUTRONIC_ICLAMP_SMS=15`, target 1.5, launch 82, floor 2.
- Also run open loop (`GPUTRONIC_OPEN_SCHED` with `fullwidth`) at fixed SM counts, at least 82, 56, and 30, so the signal can be read with the count held still.

**Repeats.** At least five runs per workload, schedule, and condition, in one session, interleaved rather than all of one kind in a row. Record each run's `rate_ref`, plant group (47 or 49 million), start temperature, and clocks. If a run lands on a different plant group, keep it and label it.

**Metrics, at windows of 1, 8, 32, and 128 ms** (8 ms is the control window):

- Correlation of each PM rate with each ground-truth rate.
- Tracking error: the PM-based Z against the pulse-based Z, after one linear map. Fit that map on a separate calibration run and freeze it. Do not refit it on a scored run.
- Lag: the cross-correlation peak, in ms.
- Noise: the SD of each component Z per window on steady holds, next to the pulse-based `z_raw` SD at the same window.
- Stability: each metric's mean, SD, min, and max across the repeats.

Report misses plainly. Do not fit.

## 5. The spin comparison

Shed blocks currently spin and will count as issued instructions and active SMs. Measure how much that contaminates the signal. Run the item 4 load step and an open-loop count sweep under:

1. Default: shed blocks spin.
2. `GPUTRONIC_IDLE_QUIET=1`: shed blocks poll `%globaltimer` for 1 ms between control-word reads. They still busy-wait, so they still issue instructions.
3. `GPUTRONIC_IDLE_EXIT=1`: shed blocks return. The host launches fresh blocks when the count rises.
4. Optional: a shed-block sleep. If the existing switches do not separate "spinning" from "yielding", you may add one test switch (suggested `GPUTRONIC_IDLE_SLEEP=1`, off by default) that puts the shed-block wait on `__nanosleep`. This is the minimal kernel change this pass allows. It does not change the law, the gains, or any default, and it is not a driver or clock change. The tenth-pass continuation ruled out "per-SM sleep" as a control mechanism; this is a measurement switch only, approved by Ben for this pass. If you read the old rule differently, argue it.

For each condition, report the instructions-issued and SM-busy signals per commanded SM count against completions, and the fraction of issued instructions that come from shed blocks. Shed-block instructions are the PM count minus what the active blocks' counted work predicts. Say whether the PM signal follows the commanded count, the work, or both.

## 6. Memory-bound kernel

Add a small standalone test program (suggested `tests/pm_membound.cu`, `make pm-membound`) that streams through a buffer larger than L2, with its size, threads, and passes recorded. It is not Gold, and it does not link the law. Its ground truth is the bytes it moves, counted by the program from completed passes. That count is the reference only and is not part of the sensor.

Run it at several sizes or SM counts, with the item 4 repeats, and report whether `Z_mem` tracks its bytes and whether `Z_inst` reads high (below its reference) while the kernel is at full bandwidth. That is the case one signal alone gets wrong.

## 7. Notes, not work for this pass

- **The simulator.** Do not tune the eighteenth-pass plant further. The 183 against 506 move gap on the primary load, and 775 against 2,226 on the ramp, stay as recorded in `docs/analysis/eighteenth-pass-2026-11-29.md`. Do not retune the lag, the noise, or the gains, and do not change `src/gputronic_sim.c`. `make sim-check` must still print the eighteenth-pass checksums. The simulator's job shifts. It becomes the place to hunt for the invariant signal before committing silicon. Once this pass shows which PM signal is invariant across workloads, a later pass can model that signal. Don't start that here.
- **Reflex is not a substitute sensor.** NVIDIA Reflex times frame boundaries from markers the app places, plus driver timestamps (submit, OS queue, GPU start and end), once per frame. It needs no profiling permission. It only fits frame-shaped work that has those markers, and it never throttles SMs: it paces the CPU so the GPU queue stays empty. It is a useful model for a possible second control action later: pacing the work producer on the CPU side alongside the SM count. Implementing that is out of scope now.
- **No redesign.** The controller redesign (hysteresis or a deadband on the command, one decision per window, an incremental form, a usable integral) waits for its own directive. So do the actuator-yield pass and the deferred sixteenth measurement.

## 8. The sixteenth-pass commit (index correction, already made)

The sixteenth directive's commit `02bf0cd` is not reachable from `origin/controller-fixes` at `30596bd`. Grok Bot's unification update of `controller-fixes` was a lease-protected non-fast-forward from `29e0547` to `30596bd`. On 2026-11-29, before this directive was committed, `git branch -r --contains 02bf0cd` printed nothing: no branch on `origin` contains it. The rest of the old `controller-fixes` chain (`5d08049` through `29e0547`, including `fb3405f`) is not on any `origin` branch either. `git cat-file -t 02bf0cd` printed `commit` in Grok Bot's clone, where only the reflog still holds it. GitHub still served the commit by SHA, but an unreachable commit can be garbage-collected on either side.

The sixteenth directive's text is not lost. `docs/directives/sixteenth-pass-2026-10-22.md` on `controller-fixes` and on `main` (copied in `a6279e1`) is identical to the file in `02bf0cd`. Its deferred measurements still stand as written. This commit corrects `docs/directives/README.md` to say so.

Do not force-push anything to fix this. Do not recreate the old chain on `controller-fixes`. If anyone wants the old commits kept on a ref, that is a new archive branch, and it is Ben's call. Don't create one in this pass. The only check here: confirm the README now matches what `git branch -r --contains 02bf0cd` shows on your machine, and say so in the report.

## 9. What success looks like

These are criteria, not predictions.

- **Branch and rule.** Work is on `test-results/2026-11-29_nineteenth-pass` (or the dated equivalent), from `e8f4083` plus the docs. Nothing on `main`. No force-push.
- **Law unchanged.** `src/gputronic_law.c` and `src/gputronic_sim.c` match `e8f4083`. `make host-check` and `make sim-check` pass with the eighteenth-pass checksums. Gold with every new switch unset behaves as before.
- **Permission recorded.** The starting value of `RmProfilingAdminOnly`, the error, the method used, and whether anything was reverted.
- **Metric names from the device.** The exact names, rollups, and chip string are recorded, along with which ones PM Sampling accepts in one pass.
- **Ceiling measured.** The shortest clean interval on the 5080, with overflow and merged-sample counts, host decode throughput, delivery delay, and sampler overhead.
- **Schema reported.** `Z_inst` and `Z_mem` under both references, how each reference was measured, the SM-busy trace, and any combination considered, with no final law picked.
- **Tracking scored.** Correlation, tracking error, lag, noise SD, and stability at 1, 8, 32, and 128 ms, against completions and counted work, on the load step, the ramp, open-loop counts, and the memory-bound kernel, with at least five repeats each.
- **Spin measured.** The share of the signal that comes from shed blocks under spin, quiet, exit, and (if added) sleep.
- **A verdict, with Grok Bot's bar.** "Sensor" if, with shed blocks exiting or sleeping, at the 8 ms window and in every repeat: correlation with the matching ground truth is at least 0.95, the tracking-error SD of Z is no more than the pulse-based `z_raw` SD at the same window, lag is no more than one window, and one frozen device-peak reference serves the compute and memory workloads. "Proxy" if it tracks but misses one of those. "Not usable" otherwise. You may argue a different bar with evidence. Report the verdict against the bar as written as well.
- **No later passes started.** No redesign, no actuator-yield work beyond the item 5 measurement switch, no sixteenth measurement, no desktop change.

## 10. Report and checks

Report at `docs/analysis/nineteenth-pass-2026-11-29.md`. Include the inventory and permission record, the metric list, the sampler shape, the ceiling table, the reference values and how each was measured, the tracking tables per window, workload, and condition, the spin comparison, the memory-bound results, the verdict, and a yes or no for each item-9 criterion. Put plots or large CSVs in the log store and name the path.

Checks:

- `make host-check` and `make sim-check` pass with `gcc` and no `nvcc`.
- The new targets build. With every new switch unset, a short Gold run gives the same `[STATS]` shape as before.
- `git ls-files logs` is empty. `.gitignore` still lists `logs/`.
- `git ls-remote origin` shows the new results branch. `main` and `controller-fixes` are not moved by this pass. Nothing was force-pushed.
- If the module option was used, the report says whether it was reverted, and `/proc/driver/nvidia/params` shows the final value.

## Follow-on (not this pass)

If the verdict is "sensor" or "proxy", the next directive decides how Z is formed from PM Sampling, and whether the controller redesign runs on that Z, on the pulse Z, or on both. The actuator-yield pass (shed SMs actually yield, with power, bandwidth, and co-runner effect at a held Z) follows from item 5. The deferred sixteenth measurement stays later. A producer-pacing second actuator, modeled on Reflex, is a later idea, not a plan.
