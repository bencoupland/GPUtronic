# Rate-based calibration and the Gold 1.0 scorecard, 2027-01-02

Fifty-sixth pass. Branch `test-results/2027-01-02_calibration-scorecard`, started from `main` at `f05abc7`. Code `dfc86d7` adds the housekeeping and the off-by-default rate calibration. Code `708b818` adds the off-by-default slow trim. Code `3d62542` keeps a trim through a short Z spike. Code `3ac1d7a` raises the trim cap to 12 SMs. The compiled law stayed Kp 1.0, Ki 1.5, Kd 0, ±1 SM / 4 ms slew, opposing-sign integral unwind k = 3, 8 ms window, 20% integral clamp, and hard 0.08 deadband. The Gold pulse batch and the 1 ms control cache stayed on. The control thread stayed unpinned. Idle-exit stayed off. The beat tracer stayed off. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2027-01-02_calibration-scorecard/`.

Every number below was measured on the RTX 5080, except where a sentence says it is an inference from those measurements or a reading of a saved calibration table.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. MPS stayed off. No neighbour was started. Holds and load steps used the full-pipe plant: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_WORK_LOAD=1`, target Z 1.5. Hold command: `./build/gputronic_gold run 300 1.5`. Load-step command: `./build/gputronic_gold loadstep 90 1.2 30 60` with `GPUTRONIC_TARGET_Z=1.5`. Light checks used the default light plant.

The machine was on the 2026-12-30 17:01:31 boot. At 04:35:56 the die was 44 °C, `display_active` read Enabled, and the idle link read gen 3 x16. The monitor was DP-0 at 3840x2160 and 60.00 Hz. The CPU governor was `schedutil`. MemAvailable before the first hold was 93,564,672 kB. `/dev/shm` had 49,417,064 KB free. This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss in the checked journals. Correctable replay and `AER:` counts were logged only.

`make host-check` printed `host-check PASS`, `beat-trace self-test PASS`, and `memory-logs self-test PASS` before the first GPU run, and again after the campaign on `3ac1d7a`. Hold logs printed `pulse_local=1`, `ctrl_cache=1`, `Kp=1.000`, `Ki=1.5000`, `cpu=unpinned`, and `i_unwind=3.0000`. Transfer and Episode link `libgputronic_gold.a`, so the same two test switches apply when the environment sets them.

Link rules followed the Pass 50 gen 3 resume. A stop would have been a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, 83 °C, or a stall over 20 ms. None of those fired. No driver, BIOS, link, or kernel parameter was changed.

Display switching used X11 DPMS on `DISPLAY=:0`: `xset dpms force off` and `xset dpms force on`. Forced-off settled to `display_active` Disabled, idle P8, and idle link gen 1 x16. The display was restored to on after the campaign and after the `on-trim2-a` stop. DPMS timeouts stayed 0.

`scripts/memory_logs.sh` sent each run's output to tmpfs. `scripts/campaign_monitor.sh` kept the 1 Hz temperature guard and the 10 s sample of link, clocks, P-state, and power. The journal scan and the full `nvidia-smi` dump ran only before and after each run. After each verified copy, the wrapper appended one row to `campaign-summary.tsv`. Every archive ends `VERIFY_PASS`.

## Housekeeping

Four items landed in `dfc86d7` before the first measured run.

1. `scripts/memory_logs.sh` writes one summary row per run. The row holds the run name, command, `GPUTRONIC_*` switches, `rate_ref`, display state, idle link, AER count, temperatures, a few 10 s samples of clocks, P-state and power, and the CPU governor. The idle link in that row comes from the monitor labels `before-NAME` and `after-NAME`. A pre-run `nvidia-smi` snapshot can differ from that label. Both are logged.
2. `xrandr` recorded 3840x2160 at 60.00 Hz before the campaign, before the later trim and load campaigns, and after the light checks.
3. Gold with no arguments prints usage and exits 1. `-h`, `--help`, and `help` print usage and exit 0. `make run` already called `./build/gputronic_gold run 30`. After the campaign, a no-argument start printed usage, exited 1, and left no Gold process.
4. The Pass 55 spectrum and autocorrelation reading is `scripts/analyze_z_noise.py`. `docs/LOGS.md` shows how to run it.

During the rebuild after the trim-cap change, one unlogged `./build/gputronic_gold run 1 1.5` ran on the default light plant. It stopped cleanly. It is not a scored run.

## Rate-based calibration

`gputronic_law_fit_table` still builds Z at 82, 61, 41, 20, and 2 SMs. With `GPUTRONIC_CAL_RATE` unset, it interpolates Z linearly to 1.5, as before. With `GPUTRONIC_CAL_RATE=1`, it interpolates the measured rates to `rate_ref / target_z` and uses that count as `n_ff`. A value other than unset, empty, `0`, or exact `1` prints `[WARN]` and stays off.

`sms_per_u` stayed the compiled Z slope of the segment that brackets `target_z`. The slope converts a Z error into an SM command. Changing the start count and the slope together would have mixed two effects. The hold comparison asked whether the starting count was the park. Host tests on ten saved Pass 54 and Pass 55 tables require the default `n_ff` and slope to match the old Z fit, and require the rate fit to sit at least 0.2 SM below that Z fit, with the slope unchanged.

On the four default holds of this pass, the printed Z-fit `n_ff` sat 1.627 to 1.733 SMs above the count that linear rate interpolation would pick from the same table:

| Hold | Printed `n_ff` | Rate-fit count | Gap |
| --- | ---: | ---: | ---: |
| on-def-a | 55.5 | 53.767 | 1.733 |
| off-def-a | 56.3 | 54.629 | 1.671 |
| off-def-b | 55.7 | 54.073 | 1.627 |
| on-def-b | 55.6 | 53.901 | 1.699 |

Those gaps are a reading of the saved tables.

A denser table near the operating point would help the start count a little. It would not close the 1% bar by itself. The Gold dynos already measure 54 SMs. Linear interpolation of the 61 SM and 41 SM rates to 54 SMs sat 0.237% below the measured 54 SM rate with the display on (`on-cal-gold-a`: linear 185,879,718.755, measured 186,321,959.359) and 0.427% below with the display off (`off-cal-gold-a`: linear 224,878,038.145, measured 225,842,752.460). Each calibration probe lasts `GPUTRONIC_GOLD_PROBE_MS`, 300 ms. Two extra probes would add about 600 ms. No denser-table switch was added. The later holds show why: the calibration switch lowered the printed start, and the closed-loop count still returned to the old park.

## Eight matched holds

The order was ON default, OFF new, OFF default, ON new, ON new, OFF default, OFF new, ON default. Every hold ended rc=0, admitted, and stopped cleanly. Display state held. `stalls20=0`. The integral never reached the rail. Scores are from 8 s to 300 s. The rate bar is mean pulse rate within 1% of `rate_ref / 1.5`.

| Hold | Display | Law | `rate_ref` | `n_ff` | Mean rate | Rate error | Median Z | Mean Z | In band | Count | Longest | Idle link |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| on-def-a | on | default | 46,674,128 | 55.5 | 31,507,839.5 | +1.259% | 1.4505 | 1.4851 | 70.2% | 55.42 (53–62) | 1.655 ms | gen 3 |
| off-cal-a | off | cal | 49,461,868 | 54.6 (Z fit 56.3) | 34,064,440.2 | +3.305% | 1.4428 | 1.4527 | 97.0% | 56.73 (55–59) | 1.620 ms | gen 1 |
| off-def-a | off | default | 49,481,368 | 56.3 | 33,957,446.2 | +2.940% | 1.4563 | 1.4579 | 96.3% | 56.55 (54–59) | 1.813 ms | gen 1 |
| on-cal-a | on | cal | 46,820,232 | 55.1 (Z fit 56.6) | 31,580,924.2 | +1.177% | 1.4533 | 1.4862 | 70.5% | 55.54 (53–60) | 1.697 ms | gen 3 |
| on-cal-b | on | cal | 46,657,384 | 55.0 (Z fit 56.5) | 31,506,134.6 | +1.290% | 1.4511 | 1.4844 | 71.4% | 55.29 (53–60) | 2.230 ms | gen 3 |
| off-def-b | off | default | 49,263,048 | 55.7 | 33,786,892.0 | +2.877% | 1.4545 | 1.4588 | 96.4% | 56.27 (54–60) | 1.641 ms | gen 1 |
| off-cal-b | off | cal | 49,446,324 | 54.5 (Z fit 56.1) | 34,068,754.6 | +3.351% | 1.4416 | 1.4521 | 96.8% | 56.75 (55–59) | 1.842 ms | gen 1 |
| on-def-b | on | default | 46,689,372 | 55.6 | 31,499,943.5 | +1.201% | 1.4534 | 1.4857 | 72.2% | 55.29 (53–60) | 1.821 ms | gen 2 / gen 3 |

Display-on default `rate_ref` sat near 46.7 million pulses/s. Display-off `rate_ref` sat near 49.3 to 49.5 million. Every hold missed the 1% bar. Display-on holds stayed about 1.18% to 1.29% high. Display-off holds stayed about 2.88% to 3.35% high. Median Z stayed near 1.44 to 1.46.

The calibration switch lowered the printed `n_ff`. The scored count did not follow it. On `off-cal-a` the printed start was 54.6, and by t=4 s the count was already 57. The scored mean count was 56.73, next to the default hold. On the display-on calibration holds the scored count stayed near 55.3 to 55.5, the same park as the default holds. The hard deadband then holds that park, because median Z near 1.45 is inside 0.08 of 1.5.

`on-cal-b` began with a 10 s sample at gen 2 while the idle-before label was gen 3. Busy samples then read gen 3. `on-def-b` had a monitor idle-before label of gen 2 and an after label of gen 3. The pre-run `nvidia-smi` snapshot for that hold read gen 3. Those idle readings are logged only. The longest campaign gap on these eight holds was 2.230 ms, on `on-cal-b`.

Rate-based calibration alone missed the 1% bar with the display on and with the display off. The directive then asked for a slow correction.

## Slow correction

`GPUTRONIC_SLOW_TRIM=1` is a separate switch, off unless the value is exact `1`. Any other set value prints `[WARN]` and stays off. The per-tick deadband stayed 0.08.

The rule, as measured on the final binary:

- While the admitted loop is tracking, sum finished pulses for 1.0 s. The window closes within 0.1 ms of that second.
- At the end of the second, if tick Z is inside the deadband and the mean pulse rate is more than 0.5% from `rate_ref / target_z`, move the held count and `n_ff` by 1 SM toward the target rate. Also write `n_ff_s[sel]`.
- Leave the integral unchanged, so the unwind does not see the step.
- Do not trim while Z is outside the deadband, while silence holds, or during calibration.
- After a trim, remember that quiet count. If tick Z leaves the deadband for less than 200 ms and then returns, slew the count back to the quiet count at 1 SM / 4 ms. If Z stays outside for 200 ms or more, keep the count the PI reached.
- Stop at 12 SMs from the calibrated start.
- The control thread runs the PI tick, then the slow trim and restore, then writes `active_sms`.

The first binary, `708b818`, had no restore and a cap of 4 SMs. A 20 s probe with both switches on met the 1% bar over 8 s to 20 s, rate error +0.149%. Four 300 s holds then missed the bar, and every hold ended at `trim_sms=-4`:

| Hold | Display | `rate_ref` | Rate error | Median Z | In band | Count | Stop |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| on-trim-a | on | 40,936,640 | +1.266% | 1.4559 | 73.2% | 48.92 (46–56) | moves=16 trim_sms=-4 |
| off-trim-a | off | 49,482,484 | +3.377% | 1.4425 | 97.7% | 56.79 (54–59) | moves=6 trim_sms=-4 |
| off-trim-b | off | 49,494,676 | +3.307% | 1.4426 | 97.7% | 56.72 (53–59) | moves=14 trim_sms=-4 |
| on-trim-b | on | 47,047,216 | +1.121% | 1.4603 | 82.1% | 55.50 (54–59) | moves=12 trim_sms=-4 |

On `on-trim-a` the first trim printed at t=11 s, `n=54 trim=-1`. By t=13 s the print was `n=54 trim=0`. A brief rate drop had driven Z above 1.58, and the PI put the SMs back. Control rate stayed about 15 to 20 kHz, and CSV gaps stayed under 2 ms. Each undone trim still counted against the 4 SM cap, so the cap was reached while the park stayed high. That reading is from the telemetry. The restore rule was added for that reason.

The restore probe, `trim2-probe`, was 20 s with the display on. Over 8 s to 20 s the rate error was −0.279%, median Z 1.5024, in band 62.7%. Stop: `moves=4 trim_sms=0 restores=289`. That window is short.

The restore hold `on-trim2-a` finished rc=0 with no stall, longest gap 1.551 ms. The official 8 s to 300 s score is contaminated: during the run `display_active` changed from Enabled to Disabled. Last Enabled 10 s sample wall 1798897748.338256. First Disabled sample wall 1798897758.479517. The run start wall was 1798897525.070179, so the blank fell about 223 s to 233 s into the run. After the run the idle link read gen 1 x16, display Disabled, P8. The campaign trap restored the display. DPMS timeouts were 0. This seat issued no blanking command. The cause of the blank is still unnamed. The journal around that hold holds correctable AER timeouts on the riser path. Those counts are logged only.

The contaminated official score was rate error +2.901%, median Z 1.4331, mean Z 1.4607, in band 70.2%, count 47.26 (43–53). The display-on portion, recomputed from 8 s to 220 s, was mean rate 27,057,588.2, error +2.249%, median Z 1.4375, mean Z 1.4708, in band 60.7%, count 47.74 (43–53). Stop: `moves=12 trim_sms=-4 restores=2596`. The 4 SM cap bound while the scored mean rate was still more than 1% high. The cap was then raised to 12. The restore stayed.

The cap-raise probe, `trim3-probe`, was 20 s with the display on. It printed `max_sms=12` and `restore_ms=200`. Over 8 s to 20 s the rate error was +0.085%, median Z 1.5092, in band 59.3%. Stop: `moves=1 trim_sms=1 restores=23`. That window is short.

## Trim holds with restore and the 12 SM cap

Four 300 s holds, both switches on, order ON, OFF, OFF, ON. Every hold ended rc=0, admitted, and stopped cleanly. Display state held. `stalls20=0`. Scores are from 8 s to 300 s.

| Hold | Display | `rate_ref` | `n_ff` | Mean rate | Rate error | Median Z | Mean Z | In band | Count | Longest | Idle link | Stop |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| on-trim3-a | on | 45,926,312 | 53.6 (Z fit 55.4) | 30,481,483.4 | −0.444% | 1.5029 | 1.5110 | 67.9% | 59.21 (51–65) | 1.787 ms | gen 3 | moves=65 trim_sms=3 restores=3974 |
| off-trim3-a | off | 49,435,176 | 54.5 (Z fit 56.0) | 33,039,234.8 | +0.250% | 1.4914 | 1.4967 | 97.1% | 55.03 (54–63) | 1.968 ms | gen 1 | moves=91 trim_sms=-5 restores=692 |
| off-trim3-b | off | 49,645,156 | 54.5 (Z fit 56.1) | 33,081,436.4 | −0.046% | 1.4957 | 1.5011 | 97.0% | 55.07 (54–61) | 1.824 ms | gen 1 | moves=40 trim_sms=-2 restores=820 |
| on-trim3-b | on | 42,184,356 | 54.3 (Z fit 55.9) | 28,223,222.8 | +0.357% | 1.4766 | 1.4972 | 82.6% | 49.49 (46–59) | 1.792 ms | gen 3 | moves=71 trim_sms=-11 restores=4410 |

All four holds met the 1% rate bar. `on-trim3-a` walked the trim to +7 and later back to +3. `on-trim3-b` ended at trim −11, inside the 12 SM cap. `integral_on_rail` was 0 on `on-trim3-a` and `off-trim3-a`, 266,041 on `off-trim3-b`, and 578,224 on `on-trim3-b`. Temperature on `on-trim3-a` ran from 43 °C to 62 °C. Busy link samples stayed gen 3.

`on-trim3-b` landed on a lower plant, `rate_ref` 42.2 million. The pre-run `nvidia-smi` snapshot read display Enabled, idle gen 2 x16, P8. The monitor before label later read gen 3. After the run the idle link read gen 3. Those idle readings are logged only. Median Z 1.4766 is 0.023 below 1.5.

Display-off in-band share was 97.0% and 97.1%. Display-on in-band share was 67.9% and 82.6%. The 90% bar asks for both display states.

The best hold candidate is both switches together. Calibration alone missed. Slow correction with restore and the 12 SM cap brought mean rate within 1% in both display states.

## Load steps

Settle was defined before any load-step run. The loop holds pulse rate. With `GPUTRONIC_WORK_LOAD=1` the 1.2 step raises work per pulse, and the controller restores the pulse rate. Settled means the trailing 1.0 s mean of pulse rate is within 1% of `rate_ref / 1.5`, and that mean then stays inside the band through the end of the step window. Time to settle is measured from the step. The aim is 1.0 s. A step fails when no such time exists before the window ends. Overshoot is the largest excursion of that trailing mean past the target, away from the pre-step rate, as a percent of the target. The up step is schedule t=30 s, scored through 60 s. The down step is schedule t=60 s, scored through 90 s. The 10 ms loadstep CSV is the scoring trace.

Order: display-on default, display-off candidate, display-off default, display-on candidate. One of each. The two display states agreed, so no step was repeated. Every run ended rc=0. Display state held. `stalls20=0`.

| Run | Display | Law | `rate_ref` | Up settle | Up overshoot | Down settle | Down overshoot | Longest |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| on-def-load-a | on | default | 41,254,596 | failed | 3.509% | failed | 0.000% | 1.656 ms |
| off-cal-load-a | off | cal+trim | 49,481,276 | 22.870 s | 0.332% | 23.710 s | 0.747% | 1.831 ms |
| off-def-load-a | off | default | 48,774,956 | failed | 6.189% | failed | 0.000% | 1.669 ms |
| on-cal-load-a | on | cal+trim | 42,702,620 | 22.080 s | 1.744% | 28.120 s | 1.873% | 1.843 ms |

Default pre-step trailing rates were already high on three of the four default steps: `on-def-load-a` up +2.402% and down +1.235%, `off-def-load-a` up +2.294%. The `off-def-load-a` down step started inside the band, at +0.099%, and still failed to stay settled. Candidate pre-step rates were inside the band: display-off −0.125% and +0.046%, display-on −0.675% and −0.244%.

The candidate settled every step. None of those settles met the 1 s aim. Default failed every step. `on-cal-load-a` ended `moves=41 trim_sms=-11 restores=1551` and `integral_on_rail=83656`. `off-cal-load-a` ended `moves=39 trim_sms=-1 restores=170`.

## Light checks

One set of Gold, Transfer, and Episode checks ran with both switches, first with the display on, then with the display off. Every gate passed. Every run ended rc=0. Display state held. `stalls20=0`. Transfer and Episode printed `cal_rate` and `slow_trim=1`.

Gold `check` first calibrates at compiled target Z 1.00, then a new handle runs the closed loop at Z 1.5. The summary `rate_ref` is that first calibration. The closed-loop `rate_ref` is the second one. Gold usual in-band share is from t >= 4 s, after that closed-loop calibration.

Transfer and Episode usual windows start at t >= 3 s. After calibration those checks sleep 4.5 s, then measure a 1 s free-run baseline at 82 SMs. On `on-cal-transfer-a` the count was 53 at t=4.400 s, 82 from t=4.600 s through t=5.800 s, and 56 at t=6.000 s. The usual window therefore includes that baseline, and the usual mean rate reads about 2% high. The closed-loop rate below is scored from t >= 6.302 s, 0.5 s after the baseline ends.

| Check | Display | Closed `rate_ref` | CHECK | `z_cont` | Usual median Z | Usual in band | Usual rate error | After baseline median Z | After baseline in band | After baseline rate error | Longest |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| on-cal-gold-a | on | 275,375,072 | 1.480 | 1.482 | 1.4845 | 63.0% | +1.360% | — | — | — | 1.840 ms |
| on-cal-transfer-a | on | 262,702.4 | 1.506 | 1.502 | 1.4861 | 81.7% | +2.194% | 1.4897 | 85.7% | +0.017% | 1.855 ms |
| on-cal-episode-a | on | 665,547.9 | 1.511 | 1.506 | 1.4823 | 81.9% | +2.365% | 1.4839 | 87.0% | −0.165% | 0.707 ms |
| off-cal-gold-a | off | 335,774,624 | 1.487 | 1.496 | 1.4850 | 92.4% | +0.563% | — | — | — | 1.858 ms |
| off-cal-transfer-a | off | 271,080.5 | 1.498 | 1.500 | 1.4992 | 92.9% | +2.449% | 1.5014 | 98.3% | −0.049% | 1.560 ms |
| off-cal-episode-a | off | 710,559.6 | 1.500 | 1.502 | 1.4923 | 91.8% | +2.746% | 1.4932 | 97.7% | −0.057% | 1.310 ms |

Gold free-run was 268,277,745.4 pulses/s with the display on and 336,781,778.5 with the display off. Display-on Gold usual mean Z was 1.4838, count 51.80 (47–56). Display-off Gold usual mean Z was 1.4931, count 53.70 (52–57). Display-on Gold in-band share 63.0% is lower than the Pass 55 display-on Gold checks at 84% to 86%. Display-off Gold 92.4% is near Pass 55's 92% to 94%. The gates still passed.

After the baseline, Transfer and Episode mean rate sat within 1% in both display states. Display-on Transfer and Episode in-band share after the baseline was 85.7% and 87.0%. Display-off was 98.3% and 97.7%.

`on-cal-episode-a` had a monitor idle-before label of gen 2 and an after label of gen 3. The pre-run `nvidia-smi` snapshot read gen 3. Logged only.

The light campaign ran from 07:56:25 to 08:19:32 and ended `LIGHTS_DONE`. Forced-off had settled to Disabled, P8, gen 1 x16. At 08:19:32 the display was restored. At 08:21:30 the die was 41 °C, `display_active` read Enabled, the idle link read gen 3 x16, and `xset` read On.

## Conditions

The governor stayed `schedutil`. Display-on idle samples were usually P3, memory clock 7001 MHz. Display-off idle samples were P8, memory clock 405 MHz, draw near 15 W. Busy hold samples stayed gen 3 x16 and P1, with draw near 180 to 191 W. Peak temperatures on the scored holds stayed at or under 63 °C. No checked journal contained `Xid`, `CmpltTO`, uncorrectable AER, or heartbeat loss.

Boot-wide `AER:` counts sometimes fell across a snapshot, including `off-def-a`, `off-def-b`, `on-trim-b`, and `off-cal-episode-a`. Those falls are journal turnover. The per-run journal is the usable window.

## Gold 1.0 scorecard

Scores use work rate or median Z, and they name the display state. Neighbour and freed-SM items wait for Pass 57.

| Criterion | Mark | Measured numbers |
| --- | --- | --- |
| Mean work rate within 1% of target | met only with both switches | Default holds missed: display on +1.201% and +1.259%, display off +2.877% and +2.940%. Calibration alone missed: display on +1.177% and +1.290%, display off +3.305% and +3.351%. Both switches, restore, cap 12: display on −0.444% and +0.357%, display off +0.250% and −0.046%. |
| At least 90% in band over 300 s, display on and off | not met | Display off met: 97.1% and 97.0% on the trim3 holds. Display on missed: 67.9% and 82.6%. |
| Settling about 1 s after load steps | not met | Candidate settled in 22.080 s, 28.120 s, 22.870 s, and 23.710 s. Default failed every step. |
| Zero stalls over 20 ms | met | Every scored run had `stalls20=0`. Longest campaign gap 2.230 ms, on `on-cal-b`. |
| Holding Z while a neighbour program runs | not tested | Pass 57. |
| Switched-off SMs actually freeing capacity | not tested | Pass 57. |
| Everything reproducible from the repo | met | Code, host tests, and named conditions are on this branch. Each scored run records display state, idle link, and `rate_ref` in `campaign-summary.tsv`. Raw logs stay in the named log directory, by the existing rule in `docs/LOGS.md`. |
| Quiet hold must not park about 0.04 below 1.5 | not met on every hold | Default and calibration-alone medians stayed 1.4416 to 1.4563. Trim3 display-off medians were 1.4914 and 1.4957. `on-trim3-a` median was 1.5029. `on-trim3-b` median was 1.4766, still 0.023 below 1.5. |

## Answers

Rate-based calibration alone does not bring the work rate within 1%, with the display on or with the display off. The printed start moved down. The closed-loop count returned to the old park, and the deadband held it.

The slow correction was needed. The first 4 SM rule, without a restore, reached its cap while the park stayed high. With the restore and the 12 SM cap, all four trim3 holds met the 1% bar in both display states. That combination did not bring display-on in-band share to 90%, and it did not settle the load steps in 1 s.

The candidate, both switches together, settled better after load steps. Default failed every step. The candidate settled every step, in 22 s to 28 s.

Neither switch is recommended for promotion. Keep both off by default. The combination is the candidate for further work. Display-on in-band share and the 1 s settle aim are still unmet. Idle-exit stayed off. The beat tracer stayed off.

The display was restored to on. At the end of the pass `display_active` read Enabled, the monitor read On, and the idle link read gen 3 x16.

`main` stays `f05abc7`. This branch is not merged.
