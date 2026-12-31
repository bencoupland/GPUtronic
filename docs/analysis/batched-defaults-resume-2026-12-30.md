# Fiftieth pass resume at gen 3, 2026-12-30

This is the Pass 50 resume after Ben's decision in `docs/directives/fiftieth-pass-resume-gen3-2026-12-30.md` (`cbac168`). The completion order `fiftieth-pass-completion-2026-12-30.md` (`fc2a371`) stays in force from its step 2 onward, with that addendum's changes. Correctable replay and `AER:` counts are logged. They do not stop a run. A stop is a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C.

The compiled-default code is `865f0a5`. The results branch is `test-results/2026-12-30_batched-defaults`. `main` stays at `fa58944`. MPS holds stay skipped. Last night's lost-build numbers are not used.

Logs are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults-gen3/`.

## Card at the resume

The machine was still on the 17:01 boot. At 19:44:

- `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13.
- `scripts/gpu_guard.sh driver-check` printed `[GUARD] driver kernel=595.112.13 userspace=595.112.13`.
- Die temperature was 42 °C.
- The link read gen 3 x16.
- MPS was not running. No `gputronic` process was running.
- This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss.
- Correctable counts were already high: 5,886 replays since reset and 8,703 `AER:` lines. Those counts are logged only.

`make host-check` printed `host-check PASS`. Gold, lib, demo, Transfer, and Episode were already built from the pushed tree.

## Step 4: short Gold check

The first GPU run was one short Gold check on the pushed build, with the pulse and cache switches unset. Startup printed `[PULSE] pulse_local=1` and `[CTRL] ctrl_cache=1 cache_us=1000`. Gain, slew, and unwind env vars were unset. The run printed `Kp=1.000 Ki=1.5000` and `[I] i_unwind=3.0000`.

The check ran from 19:44:45 to 19:45:26 and stopped cleanly. No stop rule fired. Die temperature went from 42 °C to 47 °C. The link stayed gen 3 x16.

| Check | CHECK mean | Continuous mean | In-band share | Dyno R² | Admission | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gold, compiled defaults | 1.504 | 1.498 | 88.2% | 1.0000 | 1 | PASS |

The gate number is the CHECK mean, 1.504, against the 1.5 request. Continuous mean Z was 1.498 over 18.003 s. Free-run was 282,188,201.6 pulses/s. Closed rate was 190,725,457.5 pulses/s. The closed-loop `rate_ref` was 284,843,776 pulses/s. Longest pulse gap was 1,967 µs. `plant=0`. `silence=0`.

Link counts for this run, logged only: before, 5,933 replays and 8,760 `AER:` lines; after, 8,988 replays and 9,070 `AER:` lines.

The later Pass 50 steps have not been run yet on this resume.
