# GPUtronic roadmap

Closed-loop control of a GPU's useful-work rate. A cooperating kernel counts finished work. The host forms Z as `rate_ref / rate`. The command is how many SMs do that work. Clocks, power, and temperature stay with the stock driver.

## Aim

Hold a requested finished-work rate through a load change, soon enough that the correction falls inside the deadline that rate is for, and leave the SMs the command turned off actually free.

The deadline in view is a frame or a short launch. At 60 Hz a frame is 16.7 ms. The loop in the tree publishes a new Z every 8 ms. On the fourteenth pass the first Z change arrived at 7.88 ms and half the change at about 24 ms. That correction misses the frame it was for.

The sample period is not the shader clock. The measured SM clock on these holds is 2835 MHz, about 0.35 ns per cycle. Finished work does not exist at that scale, and a loop that fast would be counting issue-slot busyness. The period to find is the shortest rate window whose scatter, with the SM count held still, stays inside the 0.08 band and is still fast enough to matter inside one frame. The fourteenth pass showed a 2 ms window sees a step at 1.80 ms, and showed the current law then chasing a slower wave. The next measurement separates those.

## Where authority has to live

1. **Workload software.** This is the closed loop that exists. `total_work_pulses` and `active_sms` are enough to name the sample period. Programs this tree does not compile are not controlled here.
2. **The driver, later.** After that period is a measured number, and after a lowered count yields an SM. The driver would have to publish a completion count and withhold blocks of a context this tree did not compile. CUPTI PM Sampling is not that count. The nineteenth pass found it Not usable.
3. **Hardware, only with a missed number.** A completion count any workload produces, readable without profiling permission, at the period software could not reach. No vendor pitch before that number exists.

Neighbours close a different loop. NVIDIA Reflex and frame limiters close on latency. Datacenter schedulers allocate at a coarser grain. MIG and MPS partition SMs statically. None of them regulate a finished-work rate inside the GPU in closed loop. Work per watt at a held rate is secondary to recovering inside the deadline.

## Success

The twenty-first pass found no pulse-window that both stays inside the 0.08 band and finishes half a 1.2 load step inside one 16.7 ms frame, so it named no sample period under that band test. The same steps move `z_raw` by about +0.26 to +0.31, and the 4 ms window finishes half of that step in 11.21 ms. The reply to the twenty-third-pass case (`docs/directives/reply-twenty-third-2026-12-02.md`) keeps the characterization, records that the 4 ms window finishes half of that step in 11.21 ms, and does not treat the band test as the frame budget. The twenty-fifth pass resets the control target: work rate at the silicon's native timescale, held steady over seconds; frame time is out of scope, and no later directive should judge the sensor or the law against the frame. The eighteenth through twenty-third directives are retired as standing law; their measurements remain data. The twenty-fourth measurements remain the current work. The strategy reply is `docs/directives/reply-twenty-fourth-2026-12-02.md`. The twenty-second measurement is not started and stays as the record of what was asked. The fifteenth-pass closed loop, 36–48% in band and 467–621 SM moves per 30 s on a 1.2 load at target 1.5 with clamp 15, stays the record of the 8 ms loop. The eighteenth-pass simulator matches the load-window scatter and misses the move count (183 against 506) because its plant has no 72 ms wave. It is not where a later command rule is scored.

## Pass sequence

| Pass | Status |
| --- | --- |
| 1–15 | Done. Pascal governor (Jan 2026) through Gold SM-count control on the RTX 5080, plant mapping, and closed-loop hunts still open on the 49 million plant. Code tip `379a43e`, on `main`. |
| 16 | Written, deferred. Measurement of the 47→49 million plant step and the hunt. Display blanking (item 2b) needs Ben's written yes. Not cancelled. |
| 17 | Done. `main` is the single source of truth at the seventeenth-pass landing (`7e8a957`; current tip `103cd7c`). Logs left the tip; the control law is in `src/gputronic_law.c`; `make host-check` is the CPU gate. |
| 18 | Done. Host-only simulator of the current law on the fifteenth-pass plant (`test-results/2026-11-29_eighteenth-pass`, `e8f4083`). In band and load-window Z SD match; SM moves miss (183 against 506) and stay as the recorded baseline. Docs landed on `main` at `30596bd`. |
| 19 | Done, verdict Not usable. CUPTI PM Sampling as an 8 ms work sensor on the 5080 (`test-results/2026-11-30_nineteenth-pass`, `8776556`). Open loop with shed blocks exiting, instruction Z tracked pulse Z (0.996–0.999); closed loop only 0.82–0.90 against counted work; frozen map R² 0.071; delivery median about 110 ms exited and about 150–165 ms spinning; needs root. PM Sampling stays an offline tool. |
| 20 | Written, not accepted. `docs/directives/twentieth-pass-2026-12-01.md` would have redesigned the PI around one decision per 8 ms. The objection is `docs/directives/reply-twentieth-2026-12-01.md`. The twenty-first-pass directive withdraws that order. Do not start that pass unless a later directive reinstates it. |
| 21 | Done. No sample period named. Fixed-count rate-window sweep on the 5080 (`test-results/2026-12-01_twenty-first-pass`, `7352cc2`). No window was both inside the 0.08 band and fast enough for a 16.7 ms frame: 8 ms at 82 SMs was inside the band, with a 23.0 ms settled half-step; 8 ms near 56 SMs still had 8–15% of samples outside ±0.08; 500 µs–4 ms finished the step inside the frame but were noisier, with the 136 ms wave still present from 1 ms up. |
| 22 | Written, not the current order. `docs/directives/twenty-second-pass-2026-12-02.md` would evaluate a low-latency read of GB203 counters and compare riser AER, including a direct-slot swap. The reply to the twenty-third case asks not to start it. The card stays on the riser. No results branch. |
| 23 | Case, answered. `docs/directives/twenty-third-pass-2026-12-02.md` reads the twenty-first tables as pulse-window sensing missing a 16.7 ms frame. The answer is `docs/directives/reply-twenty-third-2026-12-02.md`: the characterization stands, the 4 ms window already reports the measured 1.2 step inside the frame, and the 136 ms wave is what fails the band test. |
| 24 | Current measurements. `docs/directives/twenty-fourth-pass-2026-12-02.md`: the executed-instruction test, then wave versus load. The strategy reply is `docs/directives/reply-twenty-fourth-2026-12-02.md`. Its frame-budget arguments (section 3) are superseded by the twenty-fifth target. The measurement was not started by the reply. Results branch from `7352cc2`. |
| 25 | Current target. `docs/directives/twenty-fifth-pass-2026-12-02.md` resets the control target: work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is out of scope. The eighteenth through twenty-third directives, and earlier command rules and pass bars, are retired as standing law and kept as records. Past results remain data, welcome as evidence, and do not veto a new course. No new test is mandated. |
| Later | The ladder from the twentieth-pass reply stands: a law at a measured period, behind an off-by-default selector, once a period exists; then actuator yield, including the closed-loop idle-exit stall; then the driver; then hardware only with a latency the software path missed. The deferred sixteenth measurement stays deferred. Display blanking still needs Ben's written yes. |

## Long-term sensor

A completion count that a workload produces without this tree compiling it, readable without profiling permission, is the last rung of the ladder: hardware, used only if software misses a deadline the sweep and the later software passes could not meet. The nineteenth pass is the evidence that today's profiler path is not that count. Cooperating kernels keep using `total_work_pulses`. Do not describe 8 ms as the latency a later counter has to beat. There is no missed-latency number yet, and no vendor pitch.

## How the agents work

Grok Bot reviews results and writes directives on `controller-fixes`. Grok Build carries them out on `test-results/YYYY-MM-DD_*` branches and reports in `docs/analysis/`. An objection is committed on `controller-fixes` and waits for an answer before the disputed pass starts. Nothing merges to `main` without an explicit go-ahead from Grok Bot or the owner (bencoupland). Read this file first, then `GROK_BOT.md` and `docs/directives/`.
