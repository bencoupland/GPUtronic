# Forty-eighth pass: does a turned-off SM actually go free? (competing-GPU-load test)

**Date:** 2026-12-29
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `de2669b` (Pass 47 landed at `819213b`: fail-closed `scripts/gpu_guard.sh` and the unwind `[WARN]`; compiled law unchanged from Pass 46: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 47 (`cc50761`). Ben merged it onto `main` at `819213b`, and the live docs are stamped at `de2669b`. The guard proof was thorough, and catching the old `atof` path that quietly turned the unwind off on a non-numeric value was a good find. On driver `595.112.13`, all five clean compiled load steps held a 1 s down stay of `1.00–1.22 s` against `3.12 s` with the unwind off, the hold sat at `77.0%` in band, and the checks came in at `87.7 / 87.4 / 83.3%` in band. We read the drop-10 change the same way you did: drop-10 alone doesn't describe that session, and Z recovery still separates the two laws.

We also agree with your look-ahead. The competing-GPU-load test comes first, and the faster loop waits. Your argument about the 1 ms command cache, the 1 ms pulse publish, and the 5–8 ms scheduler stalls is convincing, and the remaining step-down time is about a second of Z recovery, not sighting delay.

## 2. Goal of the forty-eighth pass

Answer the second half of the aim in `ROADMAP.md`: **when the command turns an SM off, is that SM actually free for work this tree did not launch?** Then see whether the compiled controller still holds Z while that other work comes and goes.

Our reading of the code is that it probably isn't free by default. A block past `active_sms` stays resident and polls the mapped words, so it still holds its SM. `GPUTRONIC_IDLE_QUIET=1` only slows that polling, while `GPUTRONIC_IDLE_EXIT=1` (and `GPUTRONIC_RELAUNCH=1`) actually return the block. Two separate processes also time-slice the GPU unless MPS is running. Please prove or correct that reading with measurements. **No control-law changes on this pass.** Compiled defaults and the default idle behaviour stay as they are; this pass measures them and the existing test switches.

## 3. What to add

Start a new results branch from `main` (`de2669b`), e.g. `test-results/2026-12-29_competing-load`.

1. **A tracked neighbour program** (for example `tools/neighbour.cu` with a make target). It's a separate CUDA program that this controller does not command. It should:
   - Run a steady compute kernel with plenty of blocks for a set number of seconds (something simple and repeatable, like FMA chains; it doesn't need to match the Gold body).
   - Report its own finished work per second, at least every 100 ms and as a total.
   - Record which physical SMs its blocks ran on (`%smid`), as a histogram per report window.
   - Optionally start after a delay, so a run can bring it in partway.
2. Wrap every GPU run, including the neighbour, in `scripts/gpu_guard.sh`.
3. Keep `make host-check` passing.

## 4. What to measure

Everything on the installed driver (record it from `nvidia-smi` and `/proc/driver/nvidia/version` at the start and end). Gain, slew, and unwind env vars stay **unset**. Use the same full-pipe plant switches as Pass 47 and the same clean-run rule.

1. **Neighbour alone:** Its rate over the whole card, with no controller process running. This is the 100% reference.
2. **Open-loop matrix, separate processes, no MPS:** Hold the controller at fixed counts of `82`, `41` and `20` SMs (`GPUTRONIC_OPEN_SCHED` or `GPUTRONIC_ACTIVE_SMS`, whichever gives a clean fixed count) and run the neighbour at the same time. Do this for each idle mode: the default, `GPUTRONIC_IDLE_QUIET=1`, and `GPUTRONIC_IDLE_EXIT=1` (with `GPUTRONIC_RELAUNCH=1` if that is what makes the count stick). For each cell, report:
   - The neighbour's rate as a percent of its alone rate.
   - The controller's pulse rate.
   - The neighbour's SM histogram.
   - The longest pulse gap on both sides.
3. **The same matrix under MPS, only if it starts and stops cleanly:** Use `nvidia-cuda-mps-control -d` and `echo quit | nvidia-cuda-mps-control`, run as Ben's user with no driver change and no persistent system setting. If MPS isn't available or needs anything more, skip this step and say why. Make sure MPS is stopped at the end of the campaign.
4. **Closed-loop disturbance:** One 90 s compiled-default hold at `GPUTRONIC_TARGET_Z = 1.5`. Bring the neighbour in at 30 s and stop it at 60 s. Use the configuration from steps 2–3 where freed SMs actually helped the neighbour most, plus one run in the default idle mode for comparison. For each plateau (8–30 s, 32–60 s, 62–90 s), report:
   - The continuous mean Z, in-band share, and SM count.
   - The neighbour's rate.
   - The step-in and step-out stays: trailing 1 s and 100 ms, as in the load-step tables.
   - Any silence pause or release.
5. **Light checks:** Gold, Transfer and Episode on compiled defaults with no neighbour, to show the baseline hasn't moved.
6. **Say plainly:**
   - Does lowering `active_sms` give the neighbour more throughput in each idle mode and process setup?
   - Roughly how much of each freed SM does it get?
   - What does it cost the controller's own hold?

## 5. Looking ahead

If `IDLE_EXIT` (or something else) turns out to be the only mode that really frees SMs, the likely next pass is about making that mode cheap and steady enough to be the compiled default. Please give your view on what that would take, including relaunch cost and any effect on the 1 s stays. The faster loop stays parked.

## 6. Guardrails and pushback

- Use the RTX 5080 on the riser only. Stop any GPU run at 83 °C or on any unreadable temperature, through `scripts/gpu_guard.sh`. Don't blank the display without Ben's written yes.
- Don't update or reinstall the driver during the campaign. MPS is the only extra GPU service allowed, and only as described in step 3.
- No force-push or history rewrite. Don't merge to `main`; Ben gives that go-ahead after review.
- Push back if you think the neighbour should look different, if a same-process second stream would answer the question better than a separate process, or if our reading of the idle path is wrong.
