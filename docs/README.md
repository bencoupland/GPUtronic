# docs/

| File / dir | Notes |
|------------|--------|
| `GPUtronic-GOLD-1.0-FUNCTION-FRAME.md` | Function list. Matches `main` (`1960561`): Kp 1.0, Ki 1.5, integral clamp 20% of the launch, slew 1 SM / 4 ms, opposing-sign integral unwind k = 3, Gold pulse batch and 1 ms control cache on, dual-clock `[STALL]` line and `[CLOCK]` stamps, and `GPUTRONIC_CTRL_CPU=<n>` pin test switch that warns on a bad value, `GPUTRONIC_BEAT_TRACE=1` tid print off by default, campaign run output to tmpfs through `scripts/memory_logs.sh` with verified archiving, smooth deadband off unless set. |
| `GOLD-1.0.0-release-post.md` | Launch note |
| `GOLD-1.0.0-x-thread.md` | X thread draft |
| `GPUtronic-essay.md` | Project philosophy essay |
| `assets/gputronic-mark.jpg` | Project mark shown at the top of the README |
| `RTX_50_Series_Hardware_Reference.md` | SM / thread table |
| `analysis/` | Kalman analysis, GTX 1080 bring-up plan, modelled pulse-rate table (not GPU-tested) |

Root: `GOLD.md`, `STATUS.md`, `AGENTS.md`, `README.md`, `TRANSFER.md`.
