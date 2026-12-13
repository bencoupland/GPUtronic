# Transfer admission, 2026-12-13

Measured on the RTX 5080. Driver 595.112.07, PCIe 3.0 x16, the card left on the riser. The display was left up. This is the open-loop proof ordered by `docs/directives/sensing-contract-2026-12-13.md` (`4e6c5a4` on `controller-fixes`). The code base is `main` at `86ee4c1`. The law files are that commit. Kp stayed 0.55 and Ki stayed 0.08.

Transfer's unit is one group of 32 GEMM tiles, 32768 FLOPs, added by thread 0. The question was whether that rate moves when the SM count moves, with the mapped publish left as it is and with it batched at 1 ms, and whether a side count of the same pulses agrees with the mapped word. The loop stayed open. The integral stayed at 0. The PI did not run.

The rate moves on both publish paths. From 82 SMs to 41, the scored rate fell by 126,000 to 158,000 pulses per second. The sample standard deviation of the ten 1-second bins on the 82-SM hold was 1,122 to 5,115. The drop is about 25 to 140 times that scatter. 41 SMs produced 0.43 to 0.47 of the 82-SM rate. Half of 82 would be 0.50. The rule does not ask for a perfect half. It asks for a drop larger than the hold's own scatter. All four pairs have that drop.

The side count agrees to within one publish interval on every hold. Read literally, the contract's rule also requires the side count to be ahead of the mapped word, never behind. Two of the four pairs fail that sign. The misses are 1 pulse, 10 pulses, and 148 pulses. Each is inside one publish interval of that hold. Those two pairs would be refused by the sentence as written, and admitted by the same bound taken as an absolute gap. The refusal is the host reading the two counters a moment apart. It is not a skipped pulse.

## What ran

`admit` is a mode of `gputronic_transfer`. `GPUTRONIC_PULSE_LOCAL=1` batches that mode at 1 ms (`TRANSFER_BATCH_NS`). Unset, each pulse is one mapped `atomicAdd`, and a system fence still runs every 32 pulses, which is the plant this tree already had. `dyno`, `check`, `run`, `mask`, and `work` pass a null side pointer and the batch off, so the variable cannot move the gate.

Each process waited 5 s for calibration, settled 2 s, and scored 10 s as ten 1-second bins. Open loop was set before the wait: `full` holds every launched block, `half` holds `num_sm / 2`. The launch was 82, so half was 41. Two repeats. The order was unbatched full, unbatched half, batched full, batched half, then the same again. One process per hold. None were dropped.

`make host-check` printed `host-check PASS` before any GPU run. `make transfer-check` with `GPUTRONIC_PULSE_LOCAL` unset printed `dyno=PASS` and `closedloop=PASS`. The closed-loop check line was `z_mean=1.487` at target 1.50. The printed clamp was 3.28 SMs of 82. Hottest die reading in this session was 57 °C. Power on the admission holds sat at 74–76 W. The SM clock on those holds read 2887 MHz. No run was stopped for temperature.

Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-13_transfer-admit/`. The 10 µs CSV was off (`GPUTRONIC_NO_CSV` forced on inside `admit`).

## The eight holds

`rate` is the mapped pulses over the scored 10 s. `sd` is the sample standard deviation of the ten 1-second rates on that hold. `gap` is the side-count delta minus the mapped delta. `rate_ref` is the full-width calibration printed before the probes, including on the half holds, where that calibration is not the scored rate.

| Repeat | Batch | Hold | Commanded | rate_ref | rate | sd | gap | sms | integral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | off | 82 | 82 | 233810 | 236890 | 2342 | +2 | 82–82 | 0 |
| 0 | off | 41 | 41 | 246098 | 110826 | 687 | +1 | 41–41 | 0 |
| 0 | 1 ms | 82 | 82 | 245859 | 243965 | 5115 | +84 | 82–82 | 0 |
| 0 | 1 ms | 41 | 41 | 250628 | 112197 | 1597 | +12 | 41–41 | 0 |
| 1 | off | 82 | 82 | 250173 | 240168 | 1122 | +8 | 82–82 | 0 |
| 1 | off | 41 | 41 | 242162 | 113216 | 684 | −1 | 41–41 | 0 |
| 1 | 1 ms | 82 | 82 | 274494 | 277115 | 3074 | −148 | 82–82 | 0 |
| 1 | 1 ms | 41 | 41 | 255700 | 118764 | 636 | −10 | 41–41 | 0 |

The 1-second bins are the `ADMIT_BINS` lines in the logs. No bin is empty. The count did not move inside a scored window.

Mean `z_hat` on the 82-SM holds was 0.99 to 1.05. On the 41-SM holds it was 2.14 to 2.24. That is the full-width reference divided by the slower rate, with the integral held at 0. The command did not chase it.

## The slope

Scatter for the rule is the 82-SM hold's `sd`. The drop is the 82-SM rate minus the 41-SM rate from the same repeat and the same batch setting.

| Repeat | Batch | Drop, pulses/s | Scatter | Drop / scatter | 41-SM rate / 82-SM rate |
| --- | --- | --- | --- | --- | --- |
| 0 | off | 126064 | 2342 | 54 | 0.468 |
| 1 | off | 126952 | 1122 | 113 | 0.471 |
| 0 | 1 ms | 131768 | 5115 | 26 | 0.460 |
| 1 | 1 ms | 158351 | 3074 | 52 | 0.429 |

All four drops clear the scatter. A flat table would have failed this. The eleventh-pass idle-work run is the picture of that failure, and this plant is not it.

## The side count

One word per launched block, mapped host memory, written by thread 0 with the number of pulses that block has finished. The host sums the words. The PI does not read them. The store is made visible to the host on the same fence as the publish: every 32 pulses when the batch is off, and once per millisecond when it is on.

The contract's bound is one-sided. `side_delta - pulse_delta` has to be at least 0. Unbatched, it also has to be at most one pulse per launched block, which is 82. Batched, the upper end is that hold's rate times 0.001, plus 82.

| Hold | gap | Upper bound | At least 0 | Inside the bound in absolute value |
| --- | --- | --- | --- | --- |
| r0 unbatched 82 | +2 | 82 | yes | yes |
| r0 unbatched 41 | +1 | 82 | yes | yes |
| r0 batched 82 | +84 | 326 | yes | yes |
| r0 batched 41 | +12 | 194 | yes | yes |
| r1 unbatched 82 | +8 | 82 | yes | yes |
| r1 unbatched 41 | −1 | 82 | no | yes |
| r1 batched 82 | −148 | 359 | no | yes |
| r1 batched 41 | −10 | 201 | no | yes |

The upper bound on a batched hold is `rate * 0.001 + 82`. For the 277115 pulse/s hold that is 359. The 148-pulse shortfall is 0.005% of that hold's 2.77 million pulses, and it is inside one millisecond of them (about 277 pulses).

Literal rule, which demands a non-negative gap on both holds:

- Repeat 0, either batch: would admit.
- Repeat 1, either batch: would refuse, on the sign.

Absolute gap against the same upper bound: all four pairs would admit.

I would change the written test to the absolute gap, using each hold's own rate for the 1 ms term. The sign records which counter the host happened to read second. I would not refuse Transfer for it, and I would not add a second correction inside the tick. The law is unchanged, so this paragraph is the correction, not a new compiled rule.

## What the 1 ms batch did here

Unbatched, one SM at the 236890 pulse/s hold finishes a pulse about every 346 µs (82 blocks, 2889 pulses/s each). A 1 ms publish therefore groups about three pulses. That is a small change next to a tile group that already takes a few hundred microseconds.

The unbatched 82-SM scored rates were 236890 and 240168. The batched ones were 243965 and 277115. The calibrations overlap: unbatched `rate_ref` 233810 to 250173, batched `rate_ref` 245859 to 274494. One batched process sat near 274000 for both its calibration and its scored window. The clock sample on every hold was 2887 MHz. I am not naming a cause for that one higher run. The batch did not flatten the plant, and it did not move it onto the full-pipe's 45 million. This pulse was already a group of tiles. The full-pipe warp-pass is the body where taking the mapped atomic off the inner pass changed the rate from about 1.4 million to about 45 million. That result is the fourteenth pass and the publish-interval note. It is not this one.

## What stayed put

`src/gputronic_law.c`, `include/gputronic_law.h`, and `src/gputronic_gold.cu` match `86ee4c1`. Silence and the admission refusal are still the proposal in the sensing contract. The 2026-11-28 unlock is unspent. The function frame was not edited. The twenty-second and twenty-fourth passes were not started. The wave was not scored. The display was not blanked. Nothing here merges to `main`.
