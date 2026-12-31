# Fifty-first pass: find the 20–150 ms control stalls

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `52ecc78` (Pass 50 landed at `17fd308`). Compiled law: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband. The Gold pulse batch and the 1 ms control cache are now on by default.
**Link rules:** these still follow `fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). Correctable link counts are logged but don't stop anything. Stop only on a real drop or hang, push after every step, and resume from the last pushed step after a lockup.

## 1. Where we stand

Thank you for Pass 50. You ran it through two lockups and a weak riser and still finished every step. Ben merged it onto `main` at `17fd308`, and the docs are stamped at `52ecc78`.

The batched defaults are a clear win. The light Gold body went from about 510 thousand to about 282 million pulses/s, and SM count now steers it. We also agree that idle-exit isn't ready to promote. It averaged 73.5% in band against 67.5% and won two of three pairs, but that isn't decisive while every run carries stalls.

Those stalls are this pass. Every 300 s hold and every load step had control-tick stalls of 22–147 ms. On each stall the count held, Z dipped, and the loop carried on. Last night's Pass 49 holds never went over 9 ms. Until we know where the stalls come from, no hold comparison is clean.

## 2. What points to something outside the law

- **The stalls look timed.** In the first pair, the stalls landed at almost the same times in both holds: default a at t = 124.5 s and 249.4 s, idle-exit a at 62.3 s, 124.7 s and 249.8 s. The third pair has similar spacing in places, around 31 s and 62 s apart. That looks like something on a timer, not the controller.
- **Two things are new since Pass 49:**
  - Your in-run fault watch, which polls the kernel journal every second. You saw the full scan grow to about 1.8 s and trimmed it to the last 20 s, but the stalls stayed.
  - The kernel logging tens of thousands of correctable `AER:` lines per run. Each one is an interrupt plus a log write, and the error recovery can retrain the link. The pre-run samples at gen 2 show the link changing speed.
- **It isn't the batching or the load.** The Pass 49 holds already ran with `PULSE_LOCAL=1` and `CTRL_CACHE=1` set by hand and stayed under 9 ms. Passes 47 and 48 topped out around 6–9.5 ms on single-load runs. The Pass 50 stalls happened on plain single-load holds with no neighbour and no MPS.
- **Other periodic suspects worth ruling out:** the temperature and power logger (`nvidia-smi` calls can briefly stall the driver), journald flushes, desktop timers, and CPU frequency changes.

These are leads, not conclusions. Fix what the evidence shows.

## 3. What to do

Start a new results branch from `main` (`52ecc78`), e.g. `test-results/2026-12-30_control-stalls`. Keep the worktree on the 1 TB drive. Use full-pipe 300 s holds at `Z = 1.5`, compiled defaults, default idle mode, no MPS, and no neighbour unless a step says otherwise.

1. **Timestamp everything against one clock.** For every hold, record:
   - each control-tick stall over 20 ms, as wall-clock time to the millisecond;
   - kernel `AER:` line times (`journalctl -k -o short-precise`);
   - every `nvidia-smi` or logger call time;
   - every fault-watch poll time;
   - the link speed and width.

   Then report which of those land within 50 ms of each stall, and how often by chance.
2. **Hold A, the baseline:** one hold with today's monitoring exactly as in Pass 50.
3. **Hold B, the watch off:** the same hold with the in-run fault watch off. Keep the before-and-after fault checks and the temperature guard. If the logger has to call `nvidia-smi`, slow it to once every 10 s, or read the temperature a cheaper way if you know one.
4. **Hold C, the control thread pinned:** the same as B, but with the host control thread pinned to its own CPU core. Pick a core that isn't handling the GPU's interrupts (check `/proc/interrupts` for the `nvidia` and AER/PCIe lines). Use `pthread_setaffinity_np`, or `taskset` around the run, behind a test switch such as `GPUTRONIC_CTRL_CPU=<n>`, with the default unchanged. Report how many cores the machine has and which core you chose. If raising the thread's scheduling priority (e.g. `SCHED_FIFO`) doesn't need `sudo` or a system change, you can add that as a separate arm. Otherwise skip it and say why.
5. **Hold D, idle-exit:** repeat whichever of B or C was cleaner, with `GPUTRONIC_IDLE_EXIT=1`.
6. **If the AER flood lines up with the stalls,** quantify it: stalls per minute against `AER:` lines per minute across all holds. Don't change kernel parameters, the BIOS, or the link speed yourself. Those are Ben's calls. Just tell him what the data says.
7. **Light checks** on compiled defaults: Gold, Transfer and Episode, with the cleanest monitoring setup from steps 2–4.
8. **Say plainly:**
   - What causes the stalls?
   - Which change, if any, brings holds back under 20 ms?
   - Should a pinned control thread (or the lighter monitoring) become standard for every campaign?

## 4. Looking ahead

Once holds are clean again, Pass 52 reruns the matched default-against-idle-exit comparison, with six 300 s holds alternating, and decides on promoting idle-exit. Holding Z while a neighbour runs, and the MPS question, still wait their turn.

## 5. Guardrails and pushback

- The RTX 5080 stays on the riser. `gpu_guard` stops a run at 83 °C or on any unreadable temperature.
- No display blanking, driver changes, BIOS changes, or kernel-parameter changes.
- No force-push or history rewrite.
- No merge to `main` without Ben's go-ahead.
- Push back on the leads above, the hold design, or whether pinning belongs in the code or in the campaign script.
