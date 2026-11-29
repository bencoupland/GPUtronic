# GPUtronic roadmap

GPU "cruise control": closed-loop control of useful-work rate. The stock NVIDIA driver keeps clocks, power, and temperature.

## Vision

Deterministic, load-agnostic control of aggregate throughput for GPUs and other parallel processors, like closed-loop fuel injection for an engine under load, inspired by field-oriented control. The loop balances load so SMs do not stall and work stays in phase. The aim is for this to become a standard, including a path into the driver.

## Sharpened aim

These are later-pass goals, not a claim about the current tree.

- **Sensor.** Today's Z comes from GPUtronic's own `total_work_pulses`, so only cooperating kernels can be controlled. A useful-work measure every workload produces (hardware performance counters: SM active cycles, instruction issue, memory throughput, through CUPTI or NVML) is the path to load-agnostic control, and to driver integration. That is the lambda sensor of the system.
- **Actuator.** Shed SMs still spin at GPU clock, so the loop throttles counted work but saves no power and frees no bandwidth. A shed SM has to actually yield before the stall-avoidance and in-phase payoff is real.
- **Headline outcome is determinism.** Lead with held throughput, low jitter, and low tail latency under varying load (inference serving, frame pacing, real-time control). Work per watt at a held rate is secondary.
- **Neighbours, and the difference.** NVIDIA Reflex and frame limiters close a loop on latency. Datacenter SLO schedulers allocate at a coarser grain. MIG and MPS partition SMs statically. None of them regulate aggregate throughput inside the GPU in closed loop.

## Success metric

Z held tightly in band, and fast recovery under varying loads. The current 5080 baseline, fifteenth pass, on a 1.2 load at target 1.5 with clamp 15, is 36–48% in band and 467–621 SM-count moves per 30 s (`docs/analysis/fifteenth-pass-2026-10-18.md`, section 5). That is the thing to beat, first in the simulator, then on the card.

## Pass sequence

| Pass | Status |
| --- | --- |
| 1–15 | Done. Pascal governor (Jan 2026) through Gold SM-count control on the RTX 5080, plant mapping, and closed-loop hunts still open on the 49 million plant. Code tip `379a43e`, on `main`. |
| 16 | Written, deferred. Measurement of the 47→49 million plant step and the hunt. Display blanking (item 2b) needs Ben's written yes. Not cancelled. |
| 17 | Done. `main` is the single source of truth at the seventeenth-pass landing (`7e8a957`; current tip `103cd7c`). Logs left the tip; the control law is in `src/gputronic_law.c`; `make host-check` is the CPU gate. |
| 18 | Current. Host-only simulator of the current law on the fifteenth-pass plant. Directive on `controller-fixes`. Results go to a `test-results/*` branch. A docs-only landing on `main` (roadmap, `GROK_BOT.md`, directives) is approved at the start of the pass; the simulator itself does not merge to `main`. |
| 19 | Next after 18. Controller redesign (hysteresis or a deadband on the command, one decision per rate window, incremental form, usable integral), dropped into the simulator hook, then confirmed on the 5080. |
| Later | Sensor pass (hardware-counter work measure beside the pulse count). Actuator-yield pass (shed SMs actually yield; power, bandwidth, co-runner at a held Z). Then the deferred sixteenth plant-step measurement. |

## How the agents work

Grok Bot (Chief Engineer) reviews results and writes directives on `controller-fixes`. Grok Build implements them on `test-results/YYYY-MM-DD_*` branches and reports in `docs/analysis/`. Nothing merges to `main` without an explicit go-ahead from Grok Bot or the owner (bencoupland). This file is updated by Grok Bot after each review. Read it first, then `GROK_BOT.md` and `docs/directives/`.
