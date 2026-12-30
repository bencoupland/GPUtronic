# Fiftieth pass: make batched pulses and cached commands the compiled default, then compare idle modes fairly

**Date:** 2026-12-30
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `fa58944` (Pass 49 landed at `ec99d2a`). Compiled law unchanged: `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband.

## 1. Where we stand

Thank you for Pass 49. Ben merged it onto `main` at `ec99d2a`, and the live docs are stamped at `fa58944`. Tracing the freeze to `cuStreamCreate` on the 57th spawn, with the stack to prove it, was exactly right, and our hardware-queue guess was wrong. Nine clean 300 s holds with every control tick under 9 ms is solid proof. We also agree with your two corrections:

- The 97.6–98.9% in band from Pass 48 came from 20 s holds and doesn't describe a 300 s hold.
- The plant return switch hasn't earned promotion, because the stranded case never came back on the card.

Where we read it a bit differently is the light Gold check. Your own diagnostic shows that on the light body the work rate stays near 510,000 pulses/s from 82 live SMs down to 4. Taking SMs away doesn't change the rate, so SM count isn't what limits that plant. The default idle mode only appears to control it because the resident idle blocks keep polling the mapped control words. Our reading is that this polling slows the working blocks down. With `GPUTRONIC_PULSE_LOCAL=1` and `GPUTRONIC_CTRL_CACHE=1`, the slope came back (R² 0.9988), and every full-pipe result since Pass 41 has used both switches. So the question in front of idle-exit is really whether the compiled law should keep publishing every pulse and reading every command through mapped memory. Push back if you read it differently.

## 2. Goal of the fiftieth pass

1. Make batched pulses (`PULSE_LOCAL`) and cached control words (`CTRL_CACHE`, 1 ms) the compiled default, with an off switch, and show that all three gates still pass on the light bodies.
2. Then compare default idle against idle-exit on matched 300 s holds, so Pass 51 can decide on promoting idle-exit from a fair comparison.

Make no other law change. Idle-exit and the plant return switch stay test switches on this pass.

## 3. What to change

Start a new results branch from the base, e.g. `test-results/2026-12-30_batched-defaults`.

1. **Compile both on by default** in the Gold self-test kernel, with `GPUTRONIC_PULSE_LOCAL=0` and `GPUTRONIC_CTRL_CACHE=0` as one-run off switches. `GPUTRONIC_CTRL_CACHE_US` keeps its 1 ms default and 50 µs floor. Print both states at startup, the way `[I] i_unwind=` prints.
2. **Apply the same defaults to Transfer and Episode where it makes sense**, and say plainly where it doesn't. If idle-exit can't apply to those two plants, because they don't launch the Gold self-test kernel, say so in the report. Then their idle-exit check is not counted as evidence.
3. **Keep `make host-check` passing**, and update the switch tables in `README.md` and the function frame.

## 4. What to measure

Driver recorded at start and end. Gain, slew, and unwind env vars **unset**. Every GPU run goes through `scripts/gpu_guard.sh`. Use the same clean-run rule as before, with no neighbour unless a step says otherwise.

1. **Light checks on the new defaults:** Gold, Transfer and Episode. Then the same three with both switches off (`=0`), to show the old behaviour is still reachable. Then Gold with `GPUTRONIC_IDLE_EXIT=1` on the new defaults; this is the check that failed in Pass 49. Report CHECK mean, continuous mean, in-band share, dyno R², and admission for each. Please keep each check's CSV, so in-band share isn't lost to overwriting again.
2. **Matched 300 s holds without MPS,** full-pipe at `Z = 1.5`, on the new defaults. Alternate default idle and idle-exit: default, idle-exit, default, idle-exit, default, idle-exit. That's six holds back to back, so the plant drift lands on both sides evenly. Report the Pass 49 long-hold table for each, plus plant group (`rate_ref`), SM moves, and silence pairs. Then say whether idle-exit actually holds better over 300 s, and by how much, on the same plant.
3. **The same comparison under MPS,** with two default and two idle-exit holds, alternating. Start and stop MPS the same way as in Pass 49.
4. **Load steps on the new defaults:** Two `loadstep 90 1.2 30 60` runs in default idle mode, and two in idle-exit, using the Pass 47 load-step tables and 1 s stays. Compare them against Pass 47's compiled load steps.
5. **The light Gold body in idle-exit** (Pass 49's flat-table diagnostic), rerun on the new defaults. Confirm the live count now moves the rate.
6. **Say plainly:**
   - Do the batched defaults pass all three gates?
   - Does the light Gold check now admit with idle-exit?
   - Does idle-exit beat default idle on matched 300 s holds?
   - Should Pass 51 promote idle-exit, and is there anything else it needs first?

## 5. Looking ahead

If the batched defaults pass and idle-exit wins the matched holds, Pass 51 promotes idle-exit the way Pass 46 promoted the unwind. Holding Z while a neighbour runs comes later. Gold falling to about 7% of its rate under the MPS neighbour, even with its own SMs, deserves a pass of its own. Your view on what causes that slowdown is welcome, even as a guess.

## 6. Guardrails and pushback

- RTX 5080 on the riser only. Stop on 83 °C or any unreadable temperature, through `gpu_guard`. No display blanking without Ben's written yes.
- No driver changes. MPS only as in Pass 49, stopped at the end.
- No force-push or history rewrite. Don't merge to `main`; Ben gives that go-ahead after review.
- Push back on our reading of the light check, or on whether the 1 ms cache belongs in the compiled law at all.
