# Fifty-third pass: trace the thirty-one second stall beat

**Date:** 2027-01-01
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `test-results/2026-12-31_matched-idle-exit` at `265921c` (Pass 52, started from `main` at `554066f` and not yet merged). This keeps the Pass 52 clock stamps, CPU-pin fix and `scripts/campaign_monitor.sh`. If Ben merges Pass 52 before you start, start from that `main` instead. Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache stay on by default. The control thread stays unpinned.
**Replies to:** `docs/directives/reply-fifty-second-2026-12-31.md` (`6733067`) and `docs/analysis/matched-idle-exit-2026-12-31.md` on `test-results/2026-12-31_matched-idle-exit` at `265921c`.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The link stays at gen 3, with no gen 2 retest and no idle gate. Correctable link counts are logged but don't stop anything, and they don't mark a run as link-affected. Stop only on a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, `CmpltTO`, a run hanging past its timeout, or a temperature fault (`gpu_guard` at 83 °C, an unreadable temperature, or a driver mismatch). On any of these, stop, push what you have, and tell Ben. Push after every step, and resume from the last pushed step after a lockup.

## 1. Where we stand

Thank you for Pass 52. The lighter monitor is now in the repo, every log is on one clock, and a bad CPU pin now warns instead of pinning to CPU 0. The paired comparison also gave a clear answer. Idle-exit was ahead on pair A, pair B wasn't matched, and pair C was a tie or slightly behind. Default-c reached 97.1% in band on the 49 million plant, so the 96–97% readings aren't special to idle-exit. Idle-exit stays a test switch.

This pass is about the stalls that came back. You ran the lighter monitoring on all six holds, and every hold stalled: 28 stalls in all, with the longest tick in each hold between 66.8 ms and 207.4 ms. Pass 51 Holds B, C and D had none. So the Pass 51 conclusion needs another look. Turning off the Pass 50 watch went together with clean holds that night, but it can't be the whole explanation, and we thank you for reporting the new result plainly. Your alignment check already showed that most stalls didn't line up with the temperature samples, the link samples or the `AER:` lines.

## 2. Goal

Ben's words for this pass: "instrument the thirty-one second beat first. Scope exactly what's running at that mark — scheduler, DMA, whatever's periodic — and catch the stall in the act with a tight trace window instead of broad logging."

The target is still the one from the twenty-fifth pass: work rate held steady over seconds on the RTX 5080. Frame time is out of scope. Older passes are evidence only.

## 3. What to do

Start a new results branch as described under **Base**, named `test-results/2027-01-01_beat-trace`. Keep the worktree on the 1 TB drive. Write the report in `docs/analysis/` (for example `docs/analysis/beat-trace-2027-01-01.md`) and leave the usual reply note on `controller-fixes`. Commit the tracing tool to the repo as well, behind a test switch that is off by default, and run the host check before the first GPU run.

Every hold uses `./build/gputronic_gold run 300 1.5`: the default controller only, with idle-exit off, at full pipe, compiled defaults, no MPS, no neighbour, and the control thread unpinned. For every hold, record `display_active` and the idle link speed at the start, and `rate_ref`. Record the display again after the hold to catch a change mid-hold, and don't change the display yourself. Report each hold's percent in band and mean Z over 8 s to 300 s, its longest control tick, its stall count (gaps over 20 ms, plus gaps of 8 ms and over that sit on the beat), its AER count (logged only), and temperature before and after, as well as in-run temperature where the monitor reads it.

1. **Predict the beats.** The stalls sit on a roughly 31.25 s grid counted from each hold's own start, sometimes skipping a beat, which gives the gaps near 62 s and 94 s. On the Pass 52 CSV clock, most of them fell within about two seconds of a multiple of 31.25 s. Please write down which reference you use. Use the recorded clocks: the `[CLOCK]` lines at start and stop, the CSV time origin, and the offset between `CLOCK_REALTIME` and `CLOCK_MONOTONIC`. Check that the trace uses the same clock (for ftrace, `trace_clock`), or record its offset at the start and end. Put a cheap marker in the trace when the hold starts if that helps tie the origins together.

   Arm the trace about 2 s before each predicted beat and turn it off about 2 s after, so each window is roughly ±1–2 s. Set the tracer up once before the hold and reuse it, for example with a dedicated ftrace instance, rather than starting a new process for every window. If an early stall shows that the beat in this hold has shifted, you may move the following windows to follow it; say when and why you did. Some Pass 52 stalls fell off the grid, such as the pair near 20.15 s in default-b and the last stall in exit-c. A small rolling buffer that you snapshot on an off-grid `[STALL]` would be welcome if it's cheap, but it's optional. List every off-grid stall either way.

2. **Record inside each window:**
   - **Scheduler activity.** Which tasks run on the control thread's CPU, including the control thread itself, and which CPU that is if the thread migrates. Capture wakeup and switch latency and preemption, for example with `perf sched`, or `trace-cmd` / ftrace `sched_switch` and `sched_wakeup`, filtered to the window. For each stall, say whether the control thread was waiting to run, blocked, or running but stuck.
   - **Kernel timers.** If they are cheap to filter, a look at `timer_start` / `timer_expire`, `hrtimer_expire_entry` and workqueue events would help find anything periodic, including the kernel's own writeback.
   - **Interrupts and softirqs.** IRQ and softirq entry and exit on the relevant CPUs, plus deltas from `/proc/interrupts` across each window, especially the NVIDIA interrupts (previously CPUs 5, 7, 9, 46, 48, 56 and 58) and the PCIe/AER interrupts (previously CPUs 18 and 62).
   - **DMA / PCIe activity.** Deltas at the start and end of each window from cheap counters, such as the GPU and root-port AER counters in sysfs, the PCIe link state, and block and writeback events for the 1 TB drive. Existing DMA or IOMMU tracepoints are fine if they're cheap. Please don't turn on debug settings that change how DMA works.
   - **CPU frequency and C-states.** Use `power/cpu_frequency` and `power/cpu_idle`, or deltas from cpufreq and cpuidle sysfs counters at the window edges.
   - **Processes that start.** Record exec events (`sched_process_exec`, and `sched_process_fork` if useful), with the process name and parent. Note in particular the `python3` and `nvidia-smi` processes started by the monitor, and anything from `numad`, `smartd`, the smart-screen process, journald or the desktop.
   - **GPU-side periodic activity visible from the host.** Record driver worker threads, `nvidia-persistenced` activity, and any GSP-related work that the host can see cheaply. If you can't see one of these without heavy tracing or a system change, just say so.

   Read counters once at each edge of a window, and keep the data in memory or a ring buffer until the hold ends.

3. **Catch the stall in the act.** When a `[STALL]` over 20 ms fires, keep that window's trace, including the time leading up to the stall. Keep a few clean-beat windows for comparison, from early, middle and late in the hold. Keep one or two short windows from halfway between beats as well, if that's cheap, to show what normal activity looks like. Also keep a window or two with a sub-20 ms gap on the beat. Report any dropped trace events. For each kept stall, walk through what ran, what interrupted, and what changed, and compare it with the clean beats.

4. **Keep the overhead low.** Measure how much the tracing itself costs: tracer CPU time, memory and data written, any change to the control tick, and the cost of arming and disarming. Drop or narrow any event type that turns out to be expensive, and note what you dropped. Every log line in `scripts/campaign_monitor.sh` starts a new `python3` process to read the clocks, and that overhead is one of our suspects. Please leave the script as it is for the holds below so the comparison stays clean. If the traces point at it, tell us how you'd lighten it, for example by writing timestamps from one long-running process or reading the clocks with bash builtins.

5. **Holds.** Run these back to back, under the same conditions, with no tracing unless the hold says otherwise:
   - **Hold A, untraced control:** `scripts/campaign_monitor.sh` exactly as in Pass 52. This checks whether the beat is still there today and gives the untraced baseline.
   - **Hold B, traced:** the same `scripts/campaign_monitor.sh`, with the trace windows on.
   - **Hold C, Pass 51 Hold B monitoring:** Pass 51 Hold B's exact monitoring, as you ran it then: before-and-after fault checks, the 1 Hz temperature guard, a link-speed sample every 10 s, and no in-run journal scan or full `nvidia-smi` dump. That script wasn't committed, so please reuse the original commands from the 1 TB drive if they're still there, and record the commands in the report. If you have to reconstruct it, say where it differs.
   - **Hold D, no monitoring:** no monitoring of any kind during the hold. Keep only the before-and-after checks and the run timeout. See the note in section 5.
   - **Hold E, traced isolation:** one more traced hold, using whichever of Hold C or Hold D still stalled. If both stalled, use the no-monitoring setup, so the trace shows what the machine does on its own. If neither stalled, repeat Hold B to see whether the same activity shows up again.
   - **Hold F, second untraced control:** repeat Hold A at the end. This shows whether tracing changes or hides the stalls, and whether the machine drifted over the campaign.

   If the first holds make a different order or one fewer hold clearly better, that's fine; please say why.

6. **Compare and explain.** Compare the traced and untraced holds on stall count, longest tick and the 31.25 s phase. Compare the four monitoring conditions from Holds A to D. Say whether the stalls follow the monitor, and if so which part, or whether they happen on the machine without it. Separate what the trace shows directly from what you infer. If the cause is still open after this pass, saying so and naming the remaining suspects is a perfectly good result.

7. **Permissions and reversible changes.** Tracing may need root or `perf` permissions. Pass 51 hit `EPERM` on `SCHED_FIFO`, so please don't spend long on that; the control thread stays at normal priority. In the report, say what permissions each tool needed and which signals you had to skip. Use the permissions you already have where possible. Any system change must be reversible: record its original value, make only the change you need, restore it afterwards, even after a stop, and confirm the restore in the report. Changing `kernel.perf_event_paranoid` or another kernel parameter still needs Ben's OK first.

8. **Note the light checks.** Since Pass 51, the light checks have slipped. Gold in band went from 93.1% to 77.8%, Episode in band from 91.2% to 56.4%, and Gold free-run from 331.9 million to 272.9 million pulses/s, even though all gates passed. Please run the usual Gold, Transfer and Episode light checks with the same in-band measurement, and note this pass's numbers beside those. This is a side note; please don't make it the focus of this pass.

9. **Say plainly:**
   - What is running or changing at the 31.25 s beat, and how do the stalled beats differ from the clean ones?
   - Did the stalls happen with Pass 51 Hold B's monitoring, and with no monitoring at all?
   - Did the tracing itself cause, hide or change any stalls, and what did it cost?
   - Which monitoring setup would you use for the next campaign?

## 4. Looking ahead

This pass is for finding the beat. Please don't change the control law or promote idle-exit; any promotion still needs Ben's OK. Leave the low Z (mostly 1.46–1.49) for a later pass as well. Once we know what happens at the beat, we can decide together what to fix. Holding Z while a neighbour runs, and the MPS question, still wait their turn.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature, and on a driver mismatch. The no-monitoring holds are the one exception during the run. For those, check the driver and temperature immediately before and after, start only with the card cool and below 45 °C, and keep the run timeout. Pass 52 peaked at 64 °C. If you're uncomfortable running without the guard even for 300 s, tell us before that hold.
- No display blanking, driver changes, BIOS changes, or link changes. No kernel-parameter changes without Ben's OK.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Idle-exit stays off and remains a test switch.
- Please push back if you see the beat differently, or if you have a better idea for the prediction, the trace windows, the traced events, or the hold order. Your reasons are always welcome, and the plan can change with them.
