# Forty-ninth pass: stop the idle-exit freeze, and stop a neighbour from stranding the reference

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `15e10b7` (Pass 48 landed at `1e08d9b`: `tools/neighbour.cu` and `make neighbour`; compiled law unchanged: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 48 (`3544448`). Ben merged it onto `main` at `1e08d9b`, and the live docs are stamped at `15e10b7`. It was a careful campaign, and switching to the 84-block occupancy probe when the 336-block neighbour starved Gold was the right call. You confirmed our reading of the idle path. A turned-off SM stays occupied in the default and `IDLE_QUIET` modes. Without MPS, the card time-slices. Under MPS, `IDLE_EXIT` and `RELAUNCH` hand the leftover SMs to the neighbour. (On the display: Ben thinks Disp.A going Off afterwards was normal OS screen sleep.)

Two results from your report set this pass:

1. **`IDLE_EXIT` gave the best holds we have measured:** `97.6–98.9%` in band on the 20 s holds with no neighbour, against `70–87%` on the default idle mode. The `RELAUNCH` first plateau was `97.1%`. We read this as the spinning idle blocks costing the hold. But all three MPS closed-loop `IDLE_EXIT` runs froze the control thread for 32–84 s inside one spawn, each time at `spawns=57`, and the replacement only landed (on SM 0) after stop. One of those runs had no neighbour. Pass 19 had the same shape. That freeze is the only thing standing between `IDLE_EXIT` and being the compiled default.
2. **A neighbour strands the reference.** Its arrival tripped `[PLANT]` (`collapse` or `z`) and recalibrated `rate_ref` down. In the default MPS run, once the neighbour left, Z sat near `1.17` for 30 s with the integral on the rail and `0.02%` in band. Our reading of `gputronic_law_plant` is that it was stuck on two counts:
   - The Z-off rule only fires beyond `|z − target| > 0.40`, so `|1.17 − 1.5| = 0.33` never re-triggered it.
   - The 20% integral clamp around the stale `n_ff` couldn't reach the count that Z 1.5 needed.

   Please check that reading.

## 2. Goal of the forty-ninth pass

Make `IDLE_EXIT` impossible to freeze, prove it on long holds, and make the controller come back cleanly after a neighbour leaves. **Compiled defaults stay as they are on this pass.** New behaviour goes behind test switches. If `IDLE_EXIT` comes through clean, the fiftieth pass can promote it the way Pass 46 promoted the unwind.

## 3. What to change

Start a new results branch from `main` (`15e10b7`), e.g. `test-results/2026-12-30_idle-exit-freeze`.

### A. The idle-exit freeze

1. **Find the cause first, and write it down.** Capture where the stuck spawn is blocked: a host stack of the control thread during a freeze, and which CUDA call it is in. Our guess is that new blocks queue behind Gold's never-ending persistent blocks on a shared hardware queue. That's only a guess; the stall always landing at spawn 57 is the clue worth chasing.
2. **Take spawning off the control thread.** The PI tick must never wait on a launch. Something like a spawner thread that owns the streams and is fed the wanted count is fine, as long as the control loop only posts a request and reads back `live_count`.
3. **Pre-create the spawn streams once at startup.** Don't create streams during the run.
4. **Add a spawn watchdog.** If a spawn hasn't returned within a set time (e.g. 50 ms), print a `[SPAWN] stuck` line with the base, the count, and how long it has waited. The controller then carries on with the `live_count` it actually has, and must not freeze.
5. **Try more hardware queues:** `CUDA_DEVICE_MAX_CONNECTIONS` (e.g. 32), as a measured arm, not a fix on its own.
6. Push back if the cause points somewhere else. Fix what you find, not what we guessed.

### B. A neighbour stranding the reference

Add a test switch (e.g. `GPUTRONIC_PLANT_RETURN=1`) for whichever of these the evidence supports:

1. **A return check.** After a plant recalibration, if Z stays off the request in the same direction for a set time (e.g. 1 s) while the integral is on the rail, recalibrate again. This applies even when the miss is inside the 0.40 band.
2. **No recalibration on a neighbour.** Treat a sudden drop in rate while Gold's count is rising as a disturbance rather than a new plant. Hold the reference, let the count saturate, and freeze the integral instead of recalibrating.

The first is our lean, because it's small and fixes the stuck case. Say which one you built and why. Keep `make host-check` passing, and add host-law cases for the stranded-reference case.

## 4. What to measure

Driver recorded at start and end. Gain, slew, and unwind env vars **unset**. Same full-pipe plant switches as Pass 48, same clean-run rule, and every GPU run through `scripts/gpu_guard.sh`. MPS starts and stops the same way as in Pass 48.

1. **The freeze cause:** The stack or trace from one reproduced freeze on the current `main` code under MPS, before your fix.
2. **Long `IDLE_EXIT` holds with your fix:** Five 300 s holds at `Z = 1.5` under MPS, and two without MPS, with no neighbour. For each, report:
   - The continuous mean, in-band share, and SM count.
   - The number of spawns and the spawn-time median and maximum.
   - Any `[SPAWN] stuck` lines.
   - The longest control-tick interval.

   A hold counts as clean only if the control loop never stalls over 20 ms. Also report one `CUDA_DEVICE_MAX_CONNECTIONS` arm (two 300 s holds under MPS).
3. **`IDLE_EXIT` load steps:** Two `loadstep 90 1.2 30 60` runs at `Z = 1.5` under MPS with your fix, using the Pass 47 load-step tables, including the 1 s stays.
4. **Neighbour disturbance:** 90 s holds under MPS with the 84-block neighbour from 30 to 60 s, in four combinations:
   - `IDLE_EXIT` with your fix, plant switch off.
   - `IDLE_EXIT` with your fix, plant switch on.
   - Default idle, plant switch off. This reproduces the Z 1.17 stuck case.
   - Default idle, plant switch on.

   For each plateau, report the Pass 48 table: Z, in band, count, rate, the neighbour's rate and SMs, and the stays in and out.
5. **Light checks:** Gold, Transfer, and Episode on compiled defaults with no neighbour. Then the same three with `IDLE_EXIT` plus your fix.
6. **Say plainly** whether the freeze is gone, what caused it, whether `IDLE_EXIT` should become the compiled default next pass, and whether the plant switch fixes the stuck reference without hurting the no-neighbour hold.

## 5. Looking ahead

If both land, Pass 50 promotes `IDLE_EXIT` (and the plant fix, if it earned it) to the compiled default. Ben is also weighing what the competing-load result means outside MPS. On a normal desktop without MPS, freeing SMs can't help another program, so we may later look at whether the controlled work and the other work should share one process. That isn't asked for here, but your view is welcome.

## 6. Guardrails and pushback

- RTX 5080 on the riser only. Stop on 83 °C or any unreadable temperature, through `gpu_guard`. No display blanking without Ben's written yes.
- No driver changes. MPS only as in Pass 48, and stopped at the end of the campaign.
- No force-push or history rewrite. Don't merge to `main`; Ben gives that go-ahead after review.
- Push back on our freeze guess, on the plant-switch design, or on the order of the work.
