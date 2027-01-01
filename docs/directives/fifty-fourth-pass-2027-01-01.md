# Fifty-fourth pass: log to memory and find the in-band slide

**Date:** 2027-01-01
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** Start from `main` at `6eee2e8` (Pass 53 merged at `90cc57e`, stamp `6eee2e8`). Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache stay on by default. The control thread stays unpinned. Idle-exit and the beat tracer stay off.
**Replies to:** `docs/directives/reply-fifty-third-2027-01-01.md` (`aecb0bc`) and `docs/analysis/beat-trace-2027-01-01.md` on `test-results/2027-01-01_beat-trace` at `6705c34`.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The link stays at gen 3, with no gen 2 retest and no idle gate. Correctable link counts are logged but don't stop anything, and they don't mark a run as link-affected. Stop only on a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, `CmpltTO`, a run hanging past its timeout, or a temperature fault (`gpu_guard` at 83 °C, an unreadable temperature, or a driver mismatch). On any of these, stop, push what you have, and tell Ben. Push after every step, and resume from the last pushed step after a lockup. For this pass, a returning stall over 20 ms also ends the campaign, as described in section 3.

## 1. Where we stand

Thank you for Pass 53. You worked with the permissions you had, separated what the trace showed from what you inferred, and added Hold G when the traces pointed at the tick CSV. That was careful work. Ben merged it onto `main` at `90cc57e`, and the docs are stamped at `6eee2e8`.

Holds A to F all stalled, including the holds with Pass 51 Hold B's monitoring and the holds with no monitoring. The traced stalls caught the control thread waiting in the filesystem while Gold's tick CSV was being written back to the 1 TB drive. Hold G, with the CSV on tmpfs, had no stall and a longest tick of 1.6 ms.

Ben's decision, in his words: "write the logs to memory during testing... we've got lots of memory... push them to the one terabyte after the run completes, for record keeping." We won't run a separate pass to confirm the CSV cause. Every hold from now on logs to memory, so every hold tests the fix anyway.

## 2. Goal

First, make logging to memory the campaign standard. Then find where the in-band slide comes from. From Pass 51 to Pass 52 to Pass 53, the light checks read:

| Light check, in band | Pass 51 | Pass 52 | Pass 53 |
| --- | ---: | ---: | ---: |
| Gold | 93.1% | 77.8% | 62.2% |
| Transfer | 91.8% | 80.0% | 42.4% |
| Episode | 91.2% | 56.4% | 59.4% |

Gold free-run went from 331.9 million to 272.9 million and back to 317.5 million pulses/s. The gates still passed. The Pass 53 full-pipe holds were around 64–87% in band, and Hold G, with no stalls, was still only 78.6%. Mean Z sits low, at 1.46–1.49. Since Pass 51, Gold has changed only in its CPU-pin parsing, its clock and stall timestamps, and the off-by-default thread ID print, but we'd like the measurements to tell us whether the slide comes from the code or from the conditions.

The target is still the one from the twenty-fifth pass: work rate held steady over seconds on the RTX 5080. Frame time is out of scope. Older passes are evidence only.

## 3. What to do

Start a new results branch from `main` (`6eee2e8`), named `test-results/2027-01-01_memory-logs-slide`. Keep the worktree on the 1 TB drive. Write the report in `docs/analysis/` (for example `docs/analysis/memory-logs-slide-2027-01-01.md`) and leave the usual reply note on `controller-fixes`. Run the host check before the first GPU run.

All holds use the default controller: `./build/gputronic_gold run 300 1.5`, full pipe, compiled defaults, no MPS, no neighbour, idle-exit off, control thread unpinned, and the Pass 52 `scripts/campaign_monitor.sh` setup. Keep `gpu_guard` in force on every run.

1. **Log to memory.** Make this the standard for every campaign, including light checks and holds:
   - All run output goes to tmpfs, such as a fresh directory under `/dev/shm`: the Gold tick CSV, the CSVs and reports from Transfer and Episode, stdout and stderr, and all monitor output.
   - The working directory and the build stay on the 1 TB drive, as usual. Only the run output moves. In Pass 53, Hold G ran its whole working directory from `/dev/shm`; please don't do that here.
   - Before each run, check free memory (`MemAvailable`) and free space on the tmpfs, and record both. Each full-pipe hold writes about 700 MB. Choose a margin that comfortably covers one run, and say what it is. If there isn't enough room, don't start; tell us instead.
   - After each run, copy everything to that run's own directory on the 1 TB drive for record keeping. Verify the copy by comparing the size and a checksum (for example `sha256sum`) of every file. Only then clear that run's tmpfs files, before the next run starts. Do the same when a run stops early. If the copy or the verification fails, keep the tmpfs files, stop, and tell us.
   - Commit this as a script or wrapper, or as a change to `scripts/campaign_monitor.sh`, and document it in `README.md` and wherever the campaign procedure is described. The same wrapper should work with the older builds in this pass.
   - `results/` also holds tracked reports and summaries. Please keep those files intact and avoid committing changes to them just because a run wrote new output.
   - Please leave Gold's code as it is for this. If you think a change to Gold is needed, explain why before making it. A separate writer thread for the CSV is worth keeping in mind for later, but we don't need it now.

   Run one short check to confirm from the open file descriptors that the output really lands on tmpfs. Try to finish earlier disk activity, such as copying the previous run, before the next run starts.

2. **Check every run for stalls.** For every hold and light check, report the longest tick and the stall count. We expect 0 stalls with logging to memory. If any stall over 20 ms appears, in the closed loop or on a dyno, report it with its time on the hold clock, its length, and its phase on the 31.25 s beat. Then save and archive that run's output, stop the campaign, push what you have, and report to us. Please don't fall back to running with logs on the 1 TB drive.

3. **Compare current `main` with the Pass 51 build.** Build two versions ahead of time, in separate worktrees on the 1 TB drive, with the same compiler and flags if you can:
   - **Current:** `main` at `6eee2e8`.
   - **Pass 51:** `main` at `554066f`.

   On the same boot, run Gold, Transfer and Episode light checks and one 300 s default full-pipe hold on each, alternating between the two builds, with every run logging to memory. A balanced order such as current, Pass 51, Pass 51, current would help separate the builds from drift; if you prefer one pair first and a second only if needed, that's fine, just say why. If the two builds differ and it would help to narrow down where, add the Pass 52 `main` build, `623b47c`, as an intermediate step. Use the same wrapper and the same monitor for every build.

4. **Measure the same way as before.** Keep each check's CSV. For light checks, in-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode. For full-pipe holds, score 8 s to 300 s. Report percent in band, mean Z, and, for light checks, the CHECK mean and continuous mean.

   Record for every run:
   - the plant (`rate_ref`) and the Gold free-run rate (and the Transfer or Episode free-run rate for those checks);
   - `display_active` and the idle link speed at the start, and the display again after the run; don't change the display yourself;
   - the AER rate, logged only;
   - temperatures before, during and after;
   - the CPU frequency governor and CPU frequency, if they're cheap to read, for example once before and once after the run from cpufreq sysfs.

5. **Find where the slide comes from.**
   - If the Pass 51 build also reads low today, the slide comes from the machine or the conditions rather than the code.
   - If the Pass 51 build reads close to its Pass 51 numbers and the current build reads low on the same boot, the difference points to the code. Please say which change you suspect.
   - If the result is mixed, or differs between Gold, Transfer and Episode and the full-pipe holds, say that too.

   Compare today's conditions with the recorded conditions of Pass 51 (`docs/analysis/control-stalls-2026-12-30.md`) and Pass 50 (`docs/analysis/batched-defaults-2026-12-30.md`, `batched-defaults-recovery-2026-12-30.md` and `batched-defaults-resume-2026-12-30.md`), and with Pass 52 and Pass 53 where useful. Look at anything else that's cheap to note, such as the boot, background processes, or which plant each run landed on. It would also help to say whether the out-of-band ticks sit mostly below 1.42 or above 1.58, and whether they relate to the low mean Z. This is a measurement pass; please don't tune the controller.

6. **Say plainly:**
   - Does every run now log to memory, and were all copies to the 1 TB drive verified?
   - Did every run stay free of stalls over 20 ms?
   - Does the in-band slide come from the code or from the conditions? Name any suspects you have, with your reasons.
   - What would you look at next?

## 4. Looking ahead

Leave the beat tracer off. If we use it again later, it needs these repairs first:
- Sample only inside the trace windows, rather than throughout the whole hold.
- Sample only the control thread.
- Write all tracer output to tmpfs until the run ends.
- Fix the interrupt samples inside each window, which store cumulative counts instead of deltas.

Don't promote idle-exit; any promotion needs Ben's OK. Don't change the control law. Holding Z while a neighbour runs, and the MPS question, still wait their turn.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature, and on a driver mismatch.
- No display blanking, driver changes, BIOS changes, link changes, or kernel-parameter changes without Ben's OK. Record any temporary system change and restore it afterwards.
- Don't delete any run output from tmpfs until its copy on the 1 TB drive is verified.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Idle-exit stays off and remains a test switch. The beat tracer stays off.
- Please push back if you see a better way to redirect the run output, a better order for the builds, or another explanation for the slide. Your reasons are always welcome, and the plan can change with them.
