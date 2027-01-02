# Display on and off, and why Z settles low, 2027-01-01

Fifty-fifth pass. Branch `test-results/2027-01-01_display-ab`, started from `main` at `3740f8f`. No source file was changed. The compiled law stayed Kp 1.0, Ki 1.5, Kd 0, ±1 SM / 4 ms slew, opposing-sign integral unwind k = 3, 8 ms window, 20% integral clamp, and hard 0.08 deadband. The Gold pulse batch and the 1 ms control cache stayed on. The control thread stayed unpinned. Idle-exit stayed off. The beat tracer stayed off. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_display-ab/`.

Every number below was measured on the RTX 5080, except where a sentence says it is an inference from those measurements or a reading of the saved calibration table.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. MPS stayed off. No neighbour was started. Light checks used the default light plant. Holds used the full-pipe plant: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_WORK_LOAD=1`, target Z 1.5. Command: `./build/gputronic_gold run 300 1.5`.

The machine was on the 2026-12-30 17:01:31 boot. At 21:54:05 the die was 39 °C, `display_active` read Enabled, and the idle link read gen 3 x16. MemAvailable was 94,233,988 kB. `/dev/shm` had 49,417,064 KB free. The CPU governor was `schedutil`. This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss in the checked journals. Correctable replay and `AER:` counts were logged only.

`make host-check` printed `host-check PASS`, `beat-trace self-test PASS`, and `memory-logs self-test PASS` before the first GPU run. The tree was built with `/usr/local/cuda-12.8/bin/nvcc -arch=sm_120 -O3 -Iinclude -Xcompiler "-Wall -Wextra" -lineinfo --use_fast_math`. Hold logs printed `pulse_local=1`, `ctrl_cache=1`, `Kp=1.000`, `Ki=1.5000`, `cpu=unpinned`, and `i_unwind=3.0000`.

Link rules followed the Pass 50 gen 3 resume. A stop would have been a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C. A stall over 20 ms would also have ended the campaign. None of those fired. No driver, BIOS, link, or kernel parameter was changed.

Before the campaign, one Gold binary was started with no arguments while checking the build. That default run wrote `results/gputronic_gold_run.csv` on the 1 TB drive, lasted 24.0 s, and had a longest gap of 1.677 ms. It is discarded. It is not one of the scored runs. The CSV was moved to `discarded-accidental-gold-noargs-run.csv`.

## Display switch

Ben approved turning the display off and on for this pass. The method was X11 DPMS on `DISPLAY=:0`, Cinnamon:

- off: `xset dpms force off`
- on: `xset dpms force on`

The same commands restored the display after the probe, after the campaign, and on the campaign exit trap. DPMS timeouts were already 0. They were not changed.

A probe at 21:52:26, before the campaign, checked forced-off against Pass 54 natural sleep. With the monitor on, `display_active` read Enabled, the idle link read gen 3 x16, the GPU was in P3, and the draw was 34.6 W. Three seconds after `xset dpms force off`, `display_active` read Disabled, the idle link read gen 1 x16, the GPU was in P8, clocks were 202 MHz SM and 405 MHz memory, and the draw was 15.1 W. At 15 s the same Disabled and gen 1 state was still there. Xorg and Cinnamon stayed listed, at 379 MiB and 50 MiB. `xset dpms force on` brought `display_active` back to Enabled and the idle link back to gen 3 x16.

That forced-off state matches Pass 54 natural sleep: `display_active` Disabled, and the idle link at gen 1 x16. Every forced-off run in the campaign started and ended in that same state. Under load the busy link still read gen 3 x16. After the load the idle link returned to gen 1.

The desktop blank or lock method was not needed. Natural sleep was not needed.

## Campaign order

The order kept display state from lining up with time alone:

1. Display on: Gold, Transfer, and Episode light checks, then hold on1.
2. Display off: Gold, Transfer, and Episode light checks, then hold off1, then hold off2, then a second set of the three light checks.
3. Display on: Gold, Transfer, and Episode light checks, then hold on2, then hold on3.
4. Display off: hold off3.
5. Display restored to on.

Light-check limit 180 s. Hold limit 380 s. Five seconds between runs, plus the display settle. The campaign ran from 21:54:22 to 23:29:57 and ended `CAMPAIGN_DONE`. Every run ended rc=0, admitted, and stopped cleanly. `display_active` stayed in the requested state before, during, and after every run. No run had to be repeated.

`scripts/memory_logs.sh` sent each run's output to tmpfs. `scripts/campaign_monitor.sh` kept the 1 Hz temperature guard and the 10 s link sample. The journal scan and the full `nvidia-smi` dump ran only before and after each run. Before and after each run the log also recorded clocks, P-state, power, the CPU governor, and the `nvidia-smi` process list.

## Pass 54 light-check conditions

These values come from the Pass 54 archives. Nothing was rerun. `rate_ref` is the first calibration line saved by the Pass 54 scorer. Boot-wide `AER:` counts are the before and after snapshots. Where the boot-wide count fell, the journal window count is the usable per-run figure. Peak temperature is the highest 1 Hz sample during the run.

| Run | `rate_ref` | Display before / after | Idle link before / after | Boot `AER:` before / after | Journal `AER:` | Temp before / after / peak |
| --- | ---: | --- | --- | --- | ---: | --- |
| a1 Gold | 306,094,080 | Enabled / Enabled | gen 3 / gen 3 | 115,585 / 116,253 | 278 | 47 / 48 / 53 |
| a1 Transfer | 254,707.4 | Enabled / Enabled | gen 3 / gen 3 | 116,722 / 117,570 | 428 | 47 / 48 / 51 |
| a1 Episode | 661,593.9 | Enabled / Enabled | gen 3 / gen 3 | 118,096 / 118,939 | 400 | 47 / 49 / 52 |
| b1 Gold | 310,639,200 | Enabled / Enabled | gen 3 / gen 3 | 122,552 / 123,243 | 281 | 43 / 45 / 49 |
| b1 Transfer | 257,510.4 | Enabled / Enabled | gen 3 / gen 3 | 123,716 / 124,547 | 409 | 44 / 46 / 49 |
| b1 Episode | 651,229.9 | Enabled / Enabled | gen 3 / gen 3 | 117,206 / 118,053 | 403 | 46 / 48 / 51 |
| b2 Gold | 312,246,112 | Enabled / Enabled | gen 3 / gen 2 | 121,617 / 122,345 | 281 | 42 / 46 / 50 |
| b2 Transfer | 266,969.1 | Disabled / Disabled | gen 1 / gen 1 | 122,574 / 122,951 | 371 | 43 / 43 / 46 |
| b2 Episode | 679,002.9 | Disabled / Disabled | gen 1 / gen 1 | 122,951 / 123,336 | 379 | 40 / 41 / 44 |
| a2 Gold | 331,916,704 | Disabled / Disabled | gen 1 / gen 1 | 125,134 / 116,895 | 239 | 39 / 41 / 46 |
| a2 Transfer | 273,921.6 | Disabled / Disabled | gen 1 / gen 1 | 116,895 / 117,274 | 372 | 39 / 41 / 44 |
| a2 Episode | 694,000.1 | Disabled / Disabled | gen 1 / gen 1 | 117,274 / 117,657 | 378 | 38 / 40 / 43 |

The a2 Gold boot-wide `AER:` count fell from 125,134 to 116,895. That snapshot pair is not a usable delta. The journal window for that run holds 239 `AER:` lines. b2 Gold is the mixed Pass 54 case: the display was still Enabled, the after idle link read gen 2, and the Gold in-band share stayed 67.8%.

Pass 54 hold conditions, from the same archives:

| Hold | `rate_ref` | Display | Idle link before / after | Journal `AER:` | Temp before / after / peak |
| --- | ---: | --- | --- | ---: | --- |
| a1 | 46,348,188 | Enabled | gen 3 / gen 2 | 2,002 | 47 / 45 / 62 |
| b1 | 45,751,516 | Enabled | gen 3 / gen 3 | 1,975 | 46 / 46 / 62 |
| b2 | 49,226,136 | Disabled | gen 1 / gen 1 | 1,793 | 38 / 44 / 63 |
| a2 | 49,467,820 | Disabled | gen 1 / gen 1 | 1,804 | 37 / 44 / 63 |

## Light checks

All twelve light-check gates passed. In-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode. The closed-loop `rate_ref` is the second calibration line, the one used by the closed loop. The longest gap is the longer of the dyno gap and the closed-loop gap.

| Run | Display | CHECK | Continuous | In band | Below 1.42 | Above 1.58 | Closed `rate_ref` | Free-run | Longest gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| on1 Gold | on | 1.452 | 1.478 | 84.1% | 8.1% | 7.9% | 313,223,488 | 313,441,332 | 1.540 ms |
| on1 Transfer | on | 1.516 | 1.469 | 79.3% | 16.9% | 3.8% | 243,086.4 | 243,676.5 | 1.732 ms |
| on1 Episode | on | 1.436 | 1.474 | 81.3% | 12.5% | 6.2% | 653,804.0 | 654,661.2 | 0.456 ms |
| off1 Gold | off | 1.463 | 1.468 | 94.3% | 2.5% | 3.2% | 335,157,376 | 338,215,380 | 1.810 ms |
| off1 Transfer | off | 1.469 | 1.474 | 92.1% | 6.7% | 1.1% | 267,717.2 | 267,151.8 | 1.766 ms |
| off1 Episode | off | 1.449 | 1.460 | 93.5% | 5.4% | 1.1% | 696,258.6 | 696,329.4 | 0.191 ms |
| off2 Gold | off | 1.456 | 1.469 | 94.0% | 2.7% | 3.3% | 336,227,456 | 332,800,929 | 1.973 ms |
| off2 Transfer | off | 1.459 | 1.473 | 92.4% | 6.8% | 0.9% | 279,516.9 | 266,609.5 | 1.725 ms |
| off2 Episode | off | 1.444 | 1.446 | 93.0% | 6.4% | 0.6% | 672,370.2 | 670,431.0 | 0.174 ms |
| on2 Gold | on | 1.470 | 1.475 | 86.3% | 7.0% | 6.7% | 315,009,216 | 311,209,498 | 1.793 ms |
| on2 Transfer | on | 1.503 | 1.470 | 80.0% | 16.5% | 3.5% | 248,948.3 | 248,324.6 | 1.770 ms |
| on2 Episode | on | 1.459 | 1.475 | 80.0% | 13.0% | 7.0% | 653,692.6 | 656,429.4 | 0.777 ms |

Display-on light checks stayed between 79% and 86% in band. Display-off light checks stayed between 92% and 94% in band. The split repeated after the display was turned back on and then off again. Gold free-run with the display on was 311 to 313 million pulses/s. With the display off it was 333 to 338 million pulses/s.

## Holds

All six holds stopped cleanly, printed `plant=0` and `integral_on_rail=0`, and stayed free of stalls over 20 ms. Scores are from 8 s to 300 s.

| Hold | Display | `rate_ref` | Mean Z | Median Z | Std Z | In band | Below 1.42 | Above 1.58 | Count | Longest gap | Peak °C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| on1 | on | 46,518,584 | 1.4784 | 1.455 | 0.0615 | 81.0% | 8.7% | 10.3% | 55.06 (52–59) | 1.694 ms | 63 |
| off1 | off | 49,498,080 | 1.4606 | 1.455 | 0.0304 | 97.1% | 1.1% | 1.8% | 56.43 (54–61) | 1.691 ms | 63 |
| off2 | off | 49,090,424 | 1.4580 | 1.455 | 0.0322 | 97.2% | 1.0% | 1.7% | 56.10 (55–60) | 1.814 ms | 63 |
| on2 | on | 46,955,196 | 1.4695 | 1.445 | 0.0579 | 78.1% | 15.1% | 6.8% | 55.88 (54–60) | 1.724 ms | 63 |
| on3 | on | 46,966,036 | 1.4782 | 1.455 | 0.0620 | 80.5% | 8.8% | 10.7% | 55.60 (54–61) | 1.553 ms | 63 |
| off3 | off | 49,498,456 | 1.4604 | 1.455 | 0.0299 | 97.2% | 1.1% | 1.7% | 56.44 (54–61) | 1.851 ms | 63 |

Every display-on hold landed on the 46.5 to 47.0 million plant. Every display-off hold landed on the 49.1 to 49.5 million plant. The two states did not share a plant on this campaign. Display-on in-band share was 78.1% to 81.0%. Display-off in-band share was 97.1% to 97.2%.

The longest gap on the whole campaign was 1.973 ms, on off2 Gold. Every archive ends `VERIFY_PASS`. After the campaign, `/dev/shm/gputronic-memory-logs` was empty, and the worktree `results/` directory was an ordinary directory again.

## Conditions on this pass

The governor stayed `schedutil` before and after every run. Display-on idle samples were usually P3, with memory clock 7001 MHz and draw near 32 to 44 W. Display-off idle samples were P8, with memory clock 405 MHz and draw near 14 to 16 W. The before snapshot of on2 Gold, taken just after the display was turned back on, still read P8 and idle gen 2. The in-run samples of that check read gen 3 and Enabled. on3 Hold's idle snapshots read P5. Those idle readings are logged only. Busy hold temperatures peaked at 63 °C.

Journal `AER:` lines during the holds were 1,973, 1,969, and 1,967 with the display on, and 1,786, 1,786, and 1,800 with the display off. Boot-wide `AER:` counts sometimes fell across a snapshot, including on1 Hold, on3 Hold, and off2 Episode. Those falls are journal turnover, not a drop in the run window. No checked journal contained `Xid`, `CmpltTO`, uncorrectable AER, or heartbeat loss.

Before the holds, `nvidia-smi` listed Xorg and Cinnamon on the GPU, about 443 MiB and 50 MiB, in both display states.

## Why Z settles low

The display-off holds have mean Z about 1.460. The display-on holds have mean Z about 1.47 to 1.48. The median tells a different story. On five of the six holds the median Z is 1.455. On on2 Hold the median is 1.445. Pass 54 shows the same medians: 1.455 or 1.445 on the display-on holds, and 1.455 or 1.465 on the display-off holds.

The display-on mean sits closer to 1.5 because the noisy plant has a high-Z tail. On this pass the display-on holds reached Z 1.75 to 1.97. The display-off holds stayed at or under 1.71, and almost all of their ticks sat between about 1.43 and 1.48. A mean pulled up by the high tail is not a hold that parked nearer the target.

Mean rate on the display-off holds was 2.7% to 2.9% above `rate_ref / 1.5`. On the display-on holds the mean rate was 1.6% to 2.2% above that target. The median Z of 1.455 is about 3.1% above the target rate. Mean integral on every hold of this pass was between -0.0001 and 0.0010. The integral never reached the rail. The integral clamp is not holding Z down.

The calibration table explains the park point. `gputronic_law_fit_table` builds Z = `rate_ref / rate` at 82, 61, 41, 20, and 2 SMs, then interpolates linearly in Z to the 1.5 target. Z is not linear in SM count. On off1 Hold the printed table is n=61, Z=1.368 and n=41, Z=1.966, and the fit returns `n_ff=56.6`. A linear interpolation of those two rates, at the count whose rate equals `rate_ref / 1.5`, lands at 55.21 SMs. The closed loop then held a mean count of 56.43, next to `n_ff`, and mean Z 1.4606. The same table, read as rates, predicts Z about 1.466 at `n_ff=56.6`.

That reading repeats. On the six holds of this pass, `n_ff` sat 0.65 to 1.81 SMs above the count that linear rate interpolation would pick for `rate_ref / 1.5`. On the three display-off holds the closed-loop mean count stayed within 0.5 SM of `n_ff`, and mean Z stayed near 1.46. Pass 54 display-off holds show the same table bias: `n_ff` 55.6 and 56.0, measured mean Z 1.4663 and 1.4654.

The hard deadband then leaves that park in place. Inside 0.08 of 1.5 the PI holds the count and does not update the integral. Z 1.455 is inside that band. On the display-off holds, `deadband_held` was about 98% of PI ticks, and SM moves were about 1,000 to 1,200. On the display-on holds, `deadband_held` was about 78% to 82% of PI ticks, and SM moves were about 5,300 to 6,200. The quiet plant spends the hold inside the deadband, at the count the biased fit chose. The noisy plant leaves the band more often, so the mean moves, while the median stays near 1.45.

The proposed fix is to choose `n_ff` from rate: the count whose table rate equals `rate_ref / target_z`, using the same measured points. That change is not applied. A later option, also not applied, is a slow integral move inside the deadband so a park at the median does not stay there. Shrinking the deadband is a poor first fix, because the display-on plant still has Z scatter of about 0.06. Any law change needs Ben's OK.

## Desktop noise

The display-on holds are noisier. Std Z was 0.058 to 0.062 with the display on, and 0.030 to 0.032 with the display off. Pass 54 std Z was 0.092 with the display on and 0.040 with the display off.

The display-on noise has a rhythm. On 10 ms means of `z_hat` from 8 s to 300 s, every display-on hold of this pass and both Pass 54 display-on holds have their strongest spectral peak at 7.52 Hz, with a second peak at 15.04 Hz. The autocorrelation at 136 ms is 0.72 to 0.78 with the display on. The strongest autocorrelation lag on those holds is 1.20 s.

7.50 Hz is one cycle every 8 frames of the 60 Hz monitor: 8 / 60 = 0.1333 s. The measured peak at 7.52 Hz, and the 1.20 s lag, which is 9 of those cycles, match that period. A 2 ms reading of on1 Hold shows the same 7.52 Hz peak. The 60 Hz line itself is weak in Z. The 16.7 ms autocorrelation is higher on the quiet display-off hold than on the display-on hold, because the quiet signal is smoother from one sample to the next. The rhythm the controller sees is the 133 ms wave, not a 60 Hz tick.

With the display off, the 7.52 Hz peak is gone. Off1 Hold's 2 ms spectrum peaks are small and sit near 3 to 7 Hz. The 136 ms autocorrelation falls to 0.11 to 0.23. Total spectral power of the 10 ms Z series is about 45 to 51 with the display on, and about 13 to 15 with the display off. Pass 54 was about 112 and 21.

The desktop is a neighbour that stays on the card in both states. Xorg and Cinnamon remain listed when the display is off. What changes is the drawing. With the display on, the plant carries a 133 ms wave, the calibration scatter is larger, and about one fifth of hold ticks leave the 0.08 band. With the display off, that wave is gone, the hold stays about 97% in band, and the remaining miss is the low park described above.

The controller should not chase that 133 ms wave sample by sample. The 8 ms window already averages part of it, and the quiet plant shows the loop can sit still when the wave is absent. A later filter or a ride-through rule would be aimed at the display-on band share. It would not, by itself, move the median from 1.455 to 1.5. That median miss is the calibration fit.

## Gold 1.0 finish line

The proposed finish line is close to the right destination, and three of its bars need a wording change before they can be scored.

Mean work rate within 1% of the target is the right kind of bar, and it is stricter than the current 0.08 deadband. On this pass the quiet holds missed it: mean rate was about 2.7% high, and the median was about 3.1% high. A 1% rate bar is about 0.015 in Z, so a hold can be 97% inside the 0.08 band and still miss Gold 1.0. That is useful, as long as the score uses the work rate, or the median Z, and not only a mean Z that scatter can pull toward 1.5.

At least 90% of ticks in band over 300 s is a fair steadiness bar. This pass met it with the display off and missed it with the display on, at 78% to 81%. The finish line should say the display state, because the two states are two plants.

Settling about 1 s after a load step, zero stalls over 20 ms, holding Z while a neighbour runs, and switched-off SMs actually freeing capacity are the right remaining aims. This pass did not remeasure the load step, the neighbour, or the free capacity. Zero stalls held here.

Reproducible from the repo should include the recorded display state, idle link, and `rate_ref`. A rerun that does not name those conditions can land on the other plant and look like a different controller.

One missing bar is the park point itself: with the display off, the hold should not sit 0.04 below 1.5 for the whole 300 s just because that value is inside the deadband.

## Answers

Display state decided the plant and the in-band share on this campaign. Every display-on hold landed near 46.5 to 47.0 million pulses/s and 78% to 81% in band. Every display-off hold landed near 49.1 to 49.5 million pulses/s and 97% in band. The light checks split the same way, and the split returned when the display was switched back. Pass 54 still has one mixed block, b2 Gold, which stayed low while the display was Enabled. On this forced A/B, the result was not mixed.

Z settles near 1.46 with the display off because the loop parks inside the deadband at the count chosen by linear interpolation of Z. The median Z is about 1.455 with the display both on and off. The display-on mean looks closer to 1.5 because of the high-Z tail. The proposed fix is to choose `n_ff` from the rate that equals `rate_ref / target_z`. The law was not changed.

Every scored run stayed free of stalls over 20 ms. The longest gap was 1.973 ms. Every copy to the 1 TB drive verified.

The forced-off display matched Pass 54 natural sleep: `display_active` Disabled, idle link gen 1 x16, and holds on the 49 million plant.

The desktop noise, with the display on, is a 7.5 Hz wave, one cycle every 8 frames of the 60 Hz monitor, about 133 ms. It is largely gone with the display off. Std Z roughly halves when the display is off.

The display was restored to on. At the end of the campaign `display_active` read Enabled, the monitor read On, and the idle link read gen 3 x16.

`main` stays `3740f8f`. This branch is not merged.
