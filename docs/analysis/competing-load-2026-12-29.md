# Competing GPU load: is a turned-off SM actually free?, 2026-12-29

Branch `test-results/2026-12-29_competing-load` at `2252d86`, started from `main` at `de2669b`. Worktree `/tmp/gputronic-competing-load`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-29_competing-load/`. The card is an RTX 5080, built with CUDA 12.8, `sm_120`. The campaign ran on driver 595.112.13. At the start, at the campaign end, and after the extra runs, `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13. The card stayed on the riser. No run was stopped for temperature. The campaign logger ran from 40 °C to 65 °C, with a peak of 217 W. Busy samples above 150 W averaged 183.9 W. Busy SM clock median was 2,857 MHz. The extra logger peaked at 58 °C and 219 W. This pass did not update or reinstall the driver. This branch is not merged to `main`.

The forty-eighth pass asked whether an SM the command turned off is actually free for work this tree did not launch, and whether the compiled controller still holds Z while that other work comes and goes. Compiled defaults stayed Kp 1.0, Ki 1.5, Kd 0, hard deadband 0.08, integral fraction 0.20, 16.40 SMs of 82, 8 ms window, slew ±1 SM / 4 ms, opposing-sign unwind k = 3, launch 82, floor 2. No control-law change. Default idle behaviour stayed as it is. Gain, slew, and unwind env vars stayed unset. Unset printed `[I] i_unwind=3.0000`.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. Open-loop holds used `./build/gputronic_gold noise <sms> 20`. Closed-loop holds used `run 90 1.5` at `GPUTRONIC_TARGET_Z=1.5`. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window. A run is clean when it has no silence release and no pulse gap longer than 20 ms. Every GPU run, including the neighbour, went through `scripts/gpu_guard.sh`.

The campaign ran from 16:39:43 to 17:00:08 local time. Extra IDLE_EXIT probes and the RELAUNCH closed-loop ran from 17:03:41 to 17:09:39. MPS started and stopped cleanly as this user. No MPS process remained after either stop. No `[GUARD]` stop printed.

## What changed

`tools/neighbour.cu` is a separate CUDA program. The controller does not command it. `make neighbour` builds `./build/neighbour`. The kernel is a persistent FMA loop, 256 threads by default, 256 rounds of four FMAs. Thread 0 of each block adds one to a mapped pulse word and to a `%smid` histogram. The host prints finished block-passes per second every 100 ms, with that window's histogram, and prints a total at the end. `--delay` waits before the launch. `--blocks`, `--threads`, and `--csv` are optional. The default width is 336 blocks, which is plenty for an 84-SM card.

The idle path on this tree matches the directive's reading. A block whose physical SM id is at or past `active_sms` stays in the kernel. By default it loops and polls the mapped words, so it still holds the SM. `GPUTRONIC_IDLE_QUIET=1` waits 1 ms between those reads and still holds the SM. `GPUTRONIC_IDLE_EXIT=1` returns the block. The host then launches replacements for holes below the command. `GPUTRONIC_RELAUNCH=1` retires the whole grid and launches the commanded count. Setting both IDLE_EXIT and RELAUNCH turns both off. Two CUDA processes without MPS time-slice the GPU. MPS lets kernels from two processes run together.

A same-process second stream would not answer this pass. The question is work this tree did not launch. The tenth pass already ran a guest kernel inside the Gold process.

## Neighbour alone

The 100% references are the neighbour totals with no controller process running. Each alone run lasted 16 s. All four used 84 SMs.

| Setup | Blocks | Total rate | Longest gap |
|---|---|---|---|
| no MPS | 336 | 171,466.5 | 1,853 µs |
| no MPS | 84 | 174,205.7 | 1,774 µs |
| MPS | 336 | 195,033.5 | 1,841 µs |
| MPS | 84 | 166,898.2 | 1,776 µs |

The 336-block kernel is the requested plenty-of-blocks load. Under MPS that width starved Gold, so the occupancy probe under MPS used 84 blocks. Percents below use the matching alone total: no-MPS 336 against 171,466.5, MPS 336 against 195,033.5, MPS 84 against 166,898.2. An overlap rate can sit above 100% of the MPS 84-block alone total. Occupancy is the histogram, not the percent.

## Open loop, separate processes, no MPS

Each cell held Gold at 82, 41, or 20 SMs for 20 s. The 336-block neighbour ran for 14 s after calibration. IDLE_EXIT held `live_count` at 82, 41, and 20 without RELAUNCH. The one calibration spawn took 563 µs, 652 µs, and 597 µs.

The neighbour used all 84 SMs in every idle mode and at every held count. Lowering `active_sms` did not raise the neighbour's rate. The neighbour kept about 61% to 68% of its alone rate. Gold's overlap rate fell with the held count and recovered after the neighbour left. Neighbour gaps rose from about 1.85 ms alone to about 4.1 ms. Gold gaps stayed under 10 ms.

| Mode | Hold | Neighbour total | Of alone | Neighbour SMs | Gold overlap | Gold gap | Neighbour gap |
|---|---|---|---|---|---|---|---|
| default | 82 | 112,045.6 | 65.3% | 84 | 15,007,116 | 6,091 µs | 4,131 µs |
| default | 41 | 109,101.1 | 63.6% | 84 | 7,659,451 | 9,514 µs | 4,159 µs |
| default | 20 | 108,439.3 | 63.2% | 84 | 3,580,874 | 8,593 µs | 4,104 µs |
| QUIET | 82 | 114,992.9 | 67.1% | 84 | 15,030,905 | 8,021 µs | 4,127 µs |
| QUIET | 41 | 117,162.4 | 68.3% | 84 | 8,027,467 | 6,418 µs | 4,102 µs |
| QUIET | 20 | 110,529.5 | 64.5% | 84 | 3,775,831 | 9,505 µs | 4,103 µs |
| EXIT | 82 | 104,767.2 | 61.1% | 84 | 14,659,413 | 9,051 µs | 4,191 µs |
| EXIT | 41 | 110,302.1 | 64.3% | 84 | 8,020,278 | 8,411 µs | 4,103 µs |
| EXIT | 20 | 104,082.1 | 60.7% | 84 | 3,921,158 | 7,014 µs | 4,100 µs |

Without MPS, returning the idle block did not give the neighbour a higher rate. The two processes still time-sliced the card. The neighbour's histogram still covered every SM.

## Open loop under MPS, 336-block neighbour

MPS started with `nvidia-cuda-mps-control -d`, pipe `/tmp/gputronic-mps-pipe`, logs under the campaign directory. It stopped with `echo quit | nvidia-cuda-mps-control`. No driver change and no persistent system setting.

The 336-block neighbour again used all 84 SMs in default, QUIET, and EXIT. It kept about 84% to 98% of the MPS 336-block alone rate. Gold's overlap rate collapsed to about 0.08–0.60 million pulses/s. That width is a competing load. It is not a clean occupancy probe, because Gold barely ran.

| Mode | Hold | Neighbour total | Of MPS alone | Neighbour SMs | Gold overlap | Gold gap | Neighbour gap |
|---|---|---|---|---|---|---|---|
| default | 82 | 175,983.3 | 90.2% | 84 | 530,403 | 6,107 µs | 1,855 µs |
| default | 41 | 188,173.3 | 96.5% | 84 | 252,645 | 5,389 µs | 1,776 µs |
| default | 20 | 180,816.7 | 92.7% | 84 | 80,591 | 7,163 µs | 1,768 µs |
| QUIET | 82 | 180,961.8 | 92.8% | 84 | 484,973 | 7,182 µs | 1,769 µs |
| QUIET | 41 | 191,478.5 | 98.2% | 84 | 604,853 | 7,351 µs | 1,836 µs |
| QUIET | 20 | 191,595.4 | 98.2% | 84 | 154,124 | 8,608 µs | 1,778 µs |
| EXIT | 82 | 168,508.3 | 86.4% | 84 | 498,922 | 6,561 µs | 1,857 µs |
| EXIT | 41 | 164,471.3 | 84.3% | 84 | 207,502 | 7,810 µs | 1,769 µs |
| EXIT | 20 | 181,879.1 | 93.3% | 84 | 203,962 | 8,631 µs | 1,771 µs |

## Open loop under MPS, 84-block occupancy probe

The 84-block neighbour is the occupancy probe. Default and QUIET left the neighbour on 82 SMs at every held count. IDLE_EXIT and RELAUNCH changed that. EXIT held `live_count` at the commanded count without RELAUNCH. The calibration spawn took 301 µs, 681 µs, and 570 µs. RELAUNCH calibration syncs were about 0.9–1.0 ms.

| Mode | Hold | Neighbour total | Of MPS alone | Neighbour SMs | Gold overlap | Gold before | Gold after | Gold gap | Neighbour gap |
|---|---|---|---|---|---|---|---|---|---|
| default | 82 | 172,288.9 | 103.2% | 82 (0–81) | 4,856,858 | 47,600,538 | 46,158,585 | 6,050 µs | 1,794 µs |
| default | 41 | 175,847.3 | 105.4% | 82 (0–81) | 9,437,612 | 23,231,511 | 24,308,296 | 5,872 µs | 1,770 µs |
| default | 20 | 179,268.4 | 107.4% | 82 (0–81) | 4,113,581 | 11,814,062 | 11,532,956 | 7,200 µs | 1,770 µs |
| QUIET | 82 | 174,238.4 | 104.4% | 82 (0–81) | 5,083,371 | 45,262,966 | 45,745,329 | 5,689 µs | 1,813 µs |
| QUIET | 41 | 203,977.9 | 122.2% | 82 (0–81) | 10,452,606 | 22,719,931 | 23,718,063 | 7,492 µs | 1,857 µs |
| QUIET | 20 | 191,898.2 | 115.0% | 82 (0–81) | 4,392,772 | 11,619,498 | 11,039,181 | 8,400 µs | 1,835 µs |
| EXIT | 82 | 199,923.3 | 119.8% | 82 (0–81) | 21,710,166 | 45,718,238 | 47,992,564 | 6,062 µs | 1,777 µs |
| EXIT | 41 | 198,733.2 | 119.1% | 43 (1–43) | 15,672,329 | 24,559,657 | 23,371,256 | 7,163 µs | 1,783 µs |
| EXIT | 20 | 191,030.2 | 114.5% | 64 (0–63) | 3,533,896 | 11,250,438 | 11,684,154 | 7,417 µs | 1,776 µs |
| RELAUNCH | 82 | 222,037.9 | 133.0% | 82 (0–81) | 10,661,266 | 46,738,730 | 46,836,435 | 5,953 µs | 1,768 µs |
| RELAUNCH | 41 | 202,234.4 | 121.2% | 43 (0–43, not 36) | 3,976,430 | 24,246,759 | 24,145,723 | 6,327 µs | 1,766 µs |
| RELAUNCH | 20 | 178,483.4 | 106.9% | 64 (0–63) | 1,249,527 | 11,277,720 | 11,834,514 | 6,682 µs | 1,772 µs |

Default and QUIET did not free an SM. The neighbour stayed on 82 SMs when Gold held 82, 41, or 20. QUIET raised the neighbour's rate at 41 and 20, to 122.2% and 115.0% of alone, while the neighbour still occupied 82 SMs. Quieter idle polling changed the share of the same SMs. It did not hand those SMs over.

EXIT and RELAUNCH did change occupancy. At hold 82 the neighbour used 82 SMs. At hold 41 it used 43 SMs. At hold 20 it used 64 SMs. Those counts match 84 minus the commanded count. Gold's own `live_count` under EXIT was 82, 41, and 20. The leftover SMs were visible to the neighbour.

The neighbour's total rate did not keep rising as more leftover SMs appeared. EXIT at 41 SMs gave 198,733.2. EXIT at 20 SMs gave 191,030.2, with 64 SMs. RELAUNCH at 20 SMs gave 178,483.4. This 84-block kernel is not strongly limited by SM count once it has about 43 SMs.

Per used SM, the neighbour alone under MPS ran at 166,898.2 / 84 = 1,987 block-passes/s. EXIT at 41 ran at 198,733.2 / 43 = 4,622. RELAUNCH at 41 ran at 4,703. Default at 41, still on 82 SMs, ran at 2,144. The leftover SMs were not shared with Gold's resident idle blocks, and the 84 neighbour blocks packed onto fewer SMs. That is why the per-SM figure rose. It is not a measurement that each freed SM delivered a full alone-card SM of extra neighbour throughput. The total neighbour rate rose by about 19% at EXIT 41, against a leftover count of 43 SMs.

EXIT at 41 kept Gold's overlap rate at 15.67 million pulses/s. RELAUNCH at 41 dropped Gold to 3.98 million. RELAUNCH at 82 gave the neighbour its highest probe rate, 222,037.9, and Gold's overlap fell to 10.66 million from 46.74 million before the neighbour.

Gold gaps on these probe runs stayed under 9 ms. Neighbour gaps stayed near 1.8 ms.

## Closed-loop disturbance

The compiled-default comparison is two runs: default idle with no MPS and the 336-block neighbour, and default idle under MPS with the 84-block neighbour. The configuration from the open-loop matrix where leftover SMs actually changed neighbour occupancy is IDLE_EXIT under MPS with the 84-block neighbour. That run stalled. A RELAUNCH run under the same MPS 84-block setup completed. The neighbour was launched when Gold printed `[TEL] t=  30s` and ran for 30 s.

The first plateau is 8–30 s. The neighbour plateau is 32–60 s. The return plateau is 62–90 s.

### Default idle, no MPS, 336-block neighbour

`rate_ref` started at 46,653,380. The first plateau held mean Z 1.4914, 69.5% in band, count 55.07 (53–60), rate 31.38 million pulses/s.

The neighbour came in at 30 s. The count rose through 57, 67, and 82 during silence hold-and-resume pairs. No `[SILENCE] state=2` printed. Then `[PLANT] reason=collapse` fired, with `rate_ema` 560,035.7 against `rate_ref` 46,653,380. Gold recalibrated to 555,552.8. The 32–60 s plateau sat at mean Z 1.3897, 26.9% in band, count 50.91 (2–82), rate 396,838 pulses/s. The neighbour total was 169,859.7, 99.1% of the no-MPS 336-block alone rate, on 84 SMs.

The neighbour left at 60 s. `[PLANT] reason=z` fired and Gold recalibrated to 46,617,644. The return plateau sat at mean Z 1.4548, 64.3% in band, count 55.04 (2–82), rate 31.35 million pulses/s.

Trailing 1 s stay after the neighbour came in was 29.694 s. Trailing 100 ms stay was 29.946 s. After the neighbour left, the 1 s stay was 5.021 s and the 100 ms stay was 29.255 s. The run printed 183 silence hold-and-resume pairs and no release. Longest pulse gap was 6,526 µs. Neighbour gap was 1,851 µs. `plant=2`. This was not a clean hold.

### Default idle, MPS, 84-block neighbour

`rate_ref` started at 46,400,768. The first plateau held mean Z 1.4906, 68.6% in band, count 54.93 (52–59), rate 31.23 million pulses/s.

The neighbour came in at 30 s. Z rose to 2.139. `[PLANT] reason=z` fired and Gold recalibrated to 21,480,474. The 32–60 s plateau sat at mean Z 1.4539, 46.1% in band, count 55.88 (2–82), rate 14.51 million pulses/s. The neighbour total was 191,292.5, on 82 SMs.

The neighbour left at 60 s. Z fell to about 0.94–1.14 and stayed there. The slow `rate_ref` remained. The return plateau sat at mean Z 1.1678, 0.02% in band, count 32.16 (31–36), rate 18.45 million pulses/s. `integral_on_rail` was 134,257.

Trailing 1 s stay after the neighbour came in was 5.052 s. Trailing 100 ms stay was 29.284 s. After the neighbour left, neither stay re-entered the band. The run printed 49 silence hold-and-resume pairs and no release. Longest pulse gap was 7,473 µs. Neighbour gap was 1,770 µs. `plant=1`. The compiled default did not hold Z after the neighbour left.

### IDLE_EXIT, MPS, 84-block neighbour

The campaign run stalled at t = 7 s, before the neighbour. The CSV ends at 6.152 s. TEL then printed a frozen Z 1.643, rate 27,507,432, and n = 54 through t = 90 s, while pulses kept rising. The last spawn printed after t = 90 s: `[SPAWN] base=53 n=1 us=83859846 count=57 ok`. The replacement landed on SM 0. `live_count` was 54. The neighbour still ran its 30 s, total 186,941.7, on 53 SMs. STATS mean Z 1.4856 is the pre-stall sample. The printed spawn time is the wait inside that spawn. The control thread calls `gold_spawn_holes` after each PI tick, so a blocked spawn freezes the loop. The 1 Hz TEL line is printed from the main thread and kept showing the last written Z.

Two 20 s IDLE_EXIT holds with no neighbour finished. Without MPS, 8–20 s mean Z was 1.4622, 97.6% in band, count 55.65 (54–59). Spawns were 27. Longest gap was 7,141 µs. Under MPS, 8–20 s mean Z was 1.4540, 98.9% in band, count 55.78 (55–57). Spawns were 15. Longest gap was 6,714 µs. Healthy spawn times on those probes were tens to hundreds of microseconds.

A 90 s IDLE_EXIT hold under MPS with no neighbour held through t = 57 s. The 8–30 s plateau sat at mean Z 1.4585, 98.4% in band, count 55.75 (54–58). The CSV ends at 57.719 s. TEL then froze at Z 1.583, rate 31,214,774, n = 58. The last spawn printed after t = 90 s: `[SPAWN] base=57 n=1 us=32294466 count=57 ok`. The replacement landed on SM 0. STATS mean Z 1.4553 is the pre-stall sample.

The IDLE_EXIT neighbour retry held the first plateau at mean Z 1.4539, 97.7% in band, count 55.74 (54–58), rate 33.89 million pulses/s. The neighbour came in at about 30.21 s. The count climbed from 55 to 70. The stall began at t = 32 s. The CSV ends at 30.283 s. TEL froze at Z 2.380, rate 20,694,856, n = 70. The last spawn printed after t = 90 s: `[SPAWN] base=69 n=1 us=59941251 count=57 ok`. The replacement landed on SM 0. `live_count` was 70. The neighbour total was 221,701.3, on 55 SMs, longest gap 207,598 µs.

All three MPS IDLE_EXIT closed-loop stalls printed `spawns=57` and a last spawn of tens of seconds, and the replacement landed on SM 0. IDLE_EXIT can hold for tens of seconds, and it can stall with no neighbour running. The nineteenth-pass closed-loop IDLE_EXIT stall is the same shape: the control thread stayed inside one host launch while the GPU kept running.

### RELAUNCH, MPS, 84-block neighbour

RELAUNCH did not stall. `rate_ref` started at 49,519,124. The first plateau held mean Z 1.4516, 97.1% in band, count 56.88 (56–59), rate 34.13 million pulses/s. First-plateau relaunch sync median was 1,013 µs.

The neighbour came in at about 30.14 s. `[PLANT] reason=collapse` fired, with `rate_ema` 9,868,178 against `rate_ref` 49,519,124. Gold recalibrated to 5,804,869.5. The 32–60 s plateau sat at mean Z 1.6225, 38.8% in band, count 79.30 (2–82), rate 3.46 million pulses/s. The neighbour total was 192,480.6, 115.3% of the MPS 84-block alone rate, on 59 SMs (0–59 except 2).

The neighbour left at 60 s. `[PLANT] reason=z` fired and Gold recalibrated to 49,509,596. The return plateau sat at mean Z 1.4188, 89.5% in band, count 56.60 (2–82), rate 34.00 million pulses/s.

Trailing 1 s stay after the neighbour came in was 26.318 s. Trailing 100 ms stay was 28.616 s. After the neighbour left, the 1 s stay was 4.996 s and the 100 ms stay was 4.709 s. The run printed 1 silence hold-and-resume pair and no release. Longest pulse gap was 6,283 µs. Neighbour gap was 1,770 µs. `plant=2`. The run printed 1,336 relaunches. Sync median over the whole run was 1,996 µs, max 3,821 µs. The first plateau held tightly. The neighbour collapsed the plant. The return plateau recovered.

| Run | Plateau | Continuous mean | In 0.08 band | Count | Rate | Neighbour |
|---|---|---|---|---|---|---|
| default, no MPS, 336 | 8–30 s | 1.4914 | 69.5% | 55.07 (53–60) | 31,378,332 | — |
| default, no MPS, 336 | 32–60 s | 1.3897 | 26.9% | 50.91 (2–82) | 396,838 | 169,859.7 on 84 SMs |
| default, no MPS, 336 | 62–90 s | 1.4548 | 64.3% | 55.04 (2–82) | 31,346,892 | — |
| default, MPS, 84 | 8–30 s | 1.4906 | 68.6% | 54.93 (52–59) | 31,225,924 | — |
| default, MPS, 84 | 32–60 s | 1.4539 | 46.1% | 55.88 (2–82) | 14,505,186 | 191,292.5 on 82 SMs |
| default, MPS, 84 | 62–90 s | 1.1678 | 0.02% | 32.16 (31–36) | 18,446,646 | — |
| RELAUNCH, MPS, 84 | 8–30 s | 1.4516 | 97.1% | 56.88 (56–59) | 34,130,288 | — |
| RELAUNCH, MPS, 84 | 32–60 s | 1.6225 | 38.8% | 79.30 (2–82) | 3,462,241 | 192,480.6 on 59 SMs |
| RELAUNCH, MPS, 84 | 62–90 s | 1.4188 | 89.5% | 56.60 (2–82) | 33,995,973 | — |
| EXIT retry, MPS, 84 | 8–30 s | 1.4539 | 97.7% | 55.74 (54–58) | 33,885,815 | stalled at 32 s |

## Checks

The checks used compiled defaults, no neighbour, and no MPS. Gain, slew, and unwind env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold | PASS | 1.478 | 1.485 | 86.0% | 327,846.3 pulses/s |
| Transfer | PASS | 1.514 | 1.489 | 81.8% | 176,148.8 pulses/s, 5.7720 GFLOP/s |
| Episode | PASS | 1.511 | 1.488 | 72.9% | 411,387.8 pulses/s, 13.4804 GFLOP/s |

Gold free-run was 489,347.4 pulses/s. Transfer free-run was 264,264.2 pulses/s, 8.6594 GFLOP/s. Episode free-run was 600,465.7 pulses/s, 19.6761 GFLOP/s. Gold dyno R² was 0.9950. Transfer R² was 0.9879. Episode R² was 0.8738. All three checks finished with `plant=0`, empty windows 0, and `integral_on_rail=0`. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 28,094 µs on Gold, 12,532 µs on Transfer, and 5,607 µs on Episode. The Gold gap equals `max_tick_us`. The gate still passed.

Against the 1.5 request, the continuous means were Gold 1.485, Transfer 1.489, and Episode 1.488.

Pass 47 on this same driver had continuous means 1.465, 1.465, and 1.470, with in-band shares 87.7%, 87.4%, and 83.3%. Tonight's continuous means sit closer to 1.5. The in-band shares are a little lower. The gates passed. The baseline has not moved off the compiled hold.

The Gold, Transfer, and Episode result files in `results/` were rewritten by these checks and are not part of this branch.

## Display

At the campaign start and at the campaign end, `nvidia-smi` showed Disp.A On. Xorg and cinnamon were attached. After the campaign, later `nvidia-smi` queries showed Disp.A Off and `display_active` Disabled. Xorg and cinnamon stayed attached. `xrandr` still showed DP-0 connected at 3840x2160. This pass did not blank the display.

## What this says

Does lowering `active_sms` give the neighbour more throughput?

- Separate processes, no MPS, default / QUIET / EXIT: no. The neighbour stayed on 84 SMs and kept about 61–68% of its alone rate at 82, 41, and 20.
- MPS, 336-block neighbour, default / QUIET / EXIT: no useful occupancy change. The neighbour stayed on 84 SMs and kept most of its alone rate, while Gold's overlap rate collapsed.
- MPS, 84-block neighbour, default: no. The neighbour stayed on 82 SMs. Its rate moved only from 103.2% to 107.4% of alone as the hold fell from 82 to 20.
- MPS, 84-block neighbour, QUIET: no occupancy change. The neighbour stayed on 82 SMs. Quieter polling raised the rate to 122.2% at hold 41.
- MPS, 84-block neighbour, EXIT: occupancy changed. Neighbour SM count followed the leftover: 82, 43, 64. Total rate was 119.8%, 119.1%, and 114.5% of alone. More leftover SMs did not keep raising throughput.
- MPS, 84-block neighbour, RELAUNCH: occupancy changed the same way. Total rate was 133.0%, 121.2%, and 106.9% of alone.

Roughly how much of each freed SM does the neighbour get? Under MPS, EXIT and RELAUNCH made leftover SMs visible. At hold 41 the neighbour used 43 SMs, matching 84 minus 41. Its total rate rose about 19% above the MPS 84-block alone run, not 43/84 of a second card. Per used SM the rate rose from 1,987 alone to about 4,622 on those 43 SMs, because the same 84 blocks packed onto fewer SMs and those SMs were not shared with resident idle Gold blocks. At hold 20 the neighbour used 64 SMs and the total rate did not rise further. Without MPS, a returned SM did not become neighbour throughput.

What does it cost the controller's own hold? On the compiled default, a neighbour coming in collapsed or recalibrated the plant. Without MPS the Gold rate fell to about 0.40 million pulses/s while the neighbour ran, then recovered after a second recalibration. Under MPS the default hold recalibrated down when the neighbour arrived, then stayed near Z 1.17 after the neighbour left, with the integral on the rail. RELAUNCH held the first plateau tightly, then the neighbour collapsed the plant to 3.46 million pulses/s; the return plateau recovered to 89.5% in band. IDLE_EXIT held a first plateau tightly and then stalled on the control thread. None of the neighbour disturbance runs was a clean compiled hold through 90 s.

The idle-path reading is confirmed for default and QUIET. EXIT and RELAUNCH free SMs under MPS. Without MPS, neither mode frees an SM for a separate process.

## Looking ahead

IDLE_EXIT and RELAUNCH are the modes that change neighbour occupancy, and only under MPS. Making IDLE_EXIT cheap and steady enough to be the compiled default would take three things.

First, the spawn stall has to go. `gold_service_width` runs on the control thread after each PI tick. `gold_spawn_holes` creates a stream and launches replacements there. On three MPS closed-loop runs, spawn 57 blocked until stop, for 32 s, 60 s, or 84 s, and the replacement landed on SM 0. The wave cap is 64 streams. The stall happened at spawn 57, before that cap. A compiled default cannot freeze the loop for tens of seconds.

Second, spawn has to stay cheap. Healthy closed-loop spawns were tens to hundreds of microseconds. Open-loop calibration spawns were 301–681 µs. The 20 s probes held with 15 and 27 spawns. That cost is acceptable only while every spawn returns.

Third, the 1 s stays have to be measured on a completed neighbour run. This pass has no finished IDLE_EXIT neighbour hold, because both neighbour attempts stalled. The RELAUNCH neighbour run is the finished free-SM comparison: 1 s stay 26.318 s in and 4.996 s out, both after a plant recalibration. RELAUNCH itself costs about 1 ms of sync per count change, and that 90 s run printed 1,336 relaunches. A closed-loop RELAUNCH hold without a neighbour was not part of this pass. The 1 s stays on a healthy IDLE_EXIT hold, with and without a neighbour, are still unmeasured.

The faster loop stays parked.

## Pushback

The 336-block neighbour is the requested plenty-of-blocks load. Under MPS it starved Gold, so the occupancy probe used 84 blocks. A same-process second stream would not answer whether work this tree did not launch can use a turned-off SM. The idle-path reading was right for default and QUIET. EXIT and RELAUNCH free SMs under MPS. Without MPS, a separate process still time-slices the card.

This branch is ready for review. `main` stays at `de2669b`. This branch is not merged.
