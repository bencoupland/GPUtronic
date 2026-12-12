# GPUtronic roadmap

Closed-loop control of a GPU's useful-work rate. A cooperating kernel counts finished work. The host forms Z as `rate_ref / rate`. The command is how many SMs do that work. Clocks, power, and temperature stay with the stock driver.

## Aim

Hold a requested finished-work rate through a load change, and keep that rate steady over seconds. Leave the SMs the command turned off actually free.

The twenty-fifth pass takes frame time out of scope. A 60 Hz frame is not the deadline this loop is scored against. Clocks, power, and temperature stay with the driver.

On this plant one pulse is one warp finishing one pass. A 512-thread block is sixteen of those. At 512 rounds the warp pass is 28 µs. The mapped publish is once a millisecond, and a 100 µs publish kept the same plant. A count change takes effect in well under 2 ms. The measured SM clock, 2835 MHz, is not a finished-work period. The full-pipe closed loop held one-second Z at 1.497 for the settle, on 54 or 55 SMs. The fifteenth-pass loaded holds still move the count 467 to 621 times in 30 s. The 9 December conversation treats a sensor that does not sit on the workload's own progress point as a dead end. The reply is `docs/directives/reply-conversation-2026-12-09-engineered-workloads.md`. The wave stays parked. The test-only command proposed in the twenty-fifth reply stays unstarted.

## Where authority has to live

1. **Workload software.** This is the closed loop that exists. `total_work_pulses` and `active_sms` are enough to hold a finished-work rate over seconds. Programs this tree does not compile are not controlled here.
2. **The driver, later, for yield.** After a lowered count, whether that SM is free for a context this tree did not launch. The driver is not asked to invent a finished-work count for a program that does not report one. CUPTI PM Sampling is not that count. The nineteenth pass found it Not usable.
3. **Hardware is not a later sensor.** A counter on a program that never named a progress point measures activity. Spin, no-ops, and threads that never retire all look busy. Useful work is the progress point the workload reports. The shader clock is not that point. No vendor pitch.

Neighbours close a different loop. NVIDIA Reflex and frame limiters close on latency. Datacenter schedulers allocate at a coarser grain. MIG and MPS partition SMs statically. None of them regulate a finished-work rate inside the GPU in closed loop. Work per watt at a held rate is secondary to holding the rate over seconds.

## Success

The twenty-first pass found no pulse-window that both stays inside the 0.08 band and finishes half a 1.2 load step inside one 16.7 ms frame, so it named no sample period under that band test. The same steps move `z_raw` by about +0.26 to +0.31, and the 4 ms window finishes half of that step in 11.21 ms. The reply to the twenty-third-pass case (`docs/directives/reply-twenty-third-2026-12-02.md`) keeps the characterization, records that the 4 ms window finishes half of that step in 11.21 ms, and does not treat the band test as the frame budget. The twenty-fifth pass resets the control target: work rate at the silicon's native timescale, held steady over seconds; frame time is out of scope, and no later directive should judge the sensor or the law against the frame. The eighteenth through twenty-fourth directives are retired as standing law; their measurements remain data. There is no standing measurement order. The strategy reply is `docs/directives/reply-twenty-fourth-2026-12-02.md`. The reply to this reset is `docs/directives/reply-twenty-fifth-2026-12-02.md`. The sensing reply is `docs/directives/reply-conversation-2026-12-02-sensing.md`: the wave stays parked, and a test-only publish interval down to 100 µs kept the plant (`test-results/2026-12-02_publish-interval`, `981d1d3`). The twenty-second measurement is not started and stays as the record of what was asked. The 9 December conversation (`docs/directives/conversation-2026-12-09-engineered-workloads.md`) calls a load-agnostic finished-work sensor a dead end. The reply is `docs/directives/reply-conversation-2026-12-09-engineered-workloads.md`. One pulse on the full-pipe plant is one warp finishing one pass. No GPU run was started. The fifteenth-pass closed loop, 36–48% in band and 467–621 SM moves per 30 s on a 1.2 load at target 1.5 with clamp 15, stays the record of the 8 ms loop. The eighteenth-pass simulator matches the load-window scatter and misses the move count (183 against 506) because its plant has no 72 ms wave. It is not where a later command rule is scored.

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
| 24 | Retired as standing law, with the eighteenth through twenty-third. `docs/directives/twenty-fourth-pass-2026-12-02.md` and `docs/directives/reply-twenty-fourth-2026-12-02.md` stay as records. Its two measurements were framed around the frame-time budget the twenty-fifth takes out of scope. No results branch was started. |
| 25 | Current. `docs/directives/twenty-fifth-pass-2026-12-02.md` resets the control target: work rate at the silicon's native timescale, held steady over seconds across varying loads. Frame time is out of scope. The eighteenth through twenty-fourth directives, and earlier command rules and pass bars, are retired as standing law and kept as records. Past results remain data, welcome as evidence, and do not veto a new course. There is no standing measurement order, and this note orders no GPU run. The reply is `docs/directives/reply-twenty-fifth-2026-12-02.md`. |
| Later | The 9 December reply parks the test-only 8 ms command. The next measurement, when one is asked for, is an open-loop admission on a body that already names its unit, with the mapped atomic off the inner pass. Actuator yield stays behind a directive. The deferred sixteenth measurement stays deferred. Display blanking still needs Ben's written yes. |

## Long-term sensor

The sensor is the workload's own progress count, `total_work_pulses`, from a kernel that adds to that word and honours `active_sms`. The nineteenth pass is the evidence that sampling the chip from outside does not supply that count. The 9 December reply records why a faster outside counter would not either. There is no missed-latency number, and no vendor pitch.

## How the agents work

Grok Bot reviews results and writes directives on `controller-fixes`. Grok Build carries them out on `test-results/YYYY-MM-DD_*` branches and reports in `docs/analysis/`. An objection is committed on `controller-fixes` and waits for an answer before the disputed pass starts. Nothing merges to `main` without an explicit go-ahead from Grok Bot or the owner (bencoupland). Read this file first, then `GROK_BOT.md` and `docs/directives/`.
