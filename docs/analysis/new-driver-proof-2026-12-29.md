# New-driver proof and fail-closed temperature stop, 2026-12-29

Branch `test-results/2026-12-29_new-driver-proof` at `0497465`, started from `main` at `e0583cb`. Worktree `/tmp/gputronic-new-driver-proof`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-29_new-driver-proof/`. The card is an RTX 5080, built with CUDA 12.8, `sm_120`. The campaign ran on driver 595.112.13. At the start and at the end, `nvidia-smi` and `/proc/driver/nvidia/version` both reported 595.112.13. The card stayed on the riser. Every logger sample stayed on PCIe gen 3 x16. No run was stopped for temperature. The campaign logger ran from 39 °C to 65 °C, with a peak of 218.89 W. No logger sample raised a power or thermal slowdown. The display stayed Enabled. This pass did not blank the display. Xorg and cinnamon were still attached after the campaign. This pass did not update or reinstall the driver. This branch is not merged to `main`.

The forty-seventh pass asked to prove the landed `main` controller on the current driver, make the temperature stop fail closed, and make a bad unwind setting visible. Compiled defaults stayed Kp 1.0, Ki 1.5, Kd 0, hard deadband 0.08, integral fraction 0.20, 16.40 SMs of 82, 8 ms window, slew ±1 SM / 4 ms, opposing-sign unwind k = 3, launch 82, floor 2. No control-law change.

`make host-check` printed `host-check PASS`. That line is the CPU law test. Every other number below is from the RTX 5080 unless a line says it is modelled.

The plant switches were `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_PULSE_LOCAL=1`, `GPUTRONIC_CTRL_CACHE=1`, and `GPUTRONIC_WORK_LOAD=1`. The scored command is `loadstep 90 1.2 30 60` at `GPUTRONIC_TARGET_Z=1.5`. Schedule time is the 10 ms CSV. The tick CSV starts about 3.00 s before schedule t = 0. Continuous Z is `z_hat` on every control tick. The 0.08 band is `|z_hat - 1.5| <= 0.08`. "Stay" is the time after the step when the trailing mean entered the band and was still inside at the end of that step window. A run is clean when it has no silence release and no pulse gap longer than 20 ms.

## What changed

`scripts/gpu_guard.sh` is the tracked fail-closed helper. A campaign sources it, or runs it. It reads `nvidia-smi --query-gpu=temperature.gpu`. A reading of 83 °C or higher stops the job and exits non-zero. A failed reading, an empty string, `[N/A]`, or any non-integer also stops the job and exits non-zero, and prints a `[GUARD]` line that says why. Before a campaign starts, it compares the loaded module version in `/proc/driver/nvidia/version` with `nvidia-smi --query-gpu=driver_version` and refuses to start on a mismatch. `GPU_GUARD_NVIDIA_SMI` can point the helper at a stub. The proof used stubs. The real driver was left alone.

If `GPUTRONIC_I_UNWIND` is set to anything other than `0`, `1`, or a value in `1 < k < 20`, `gputronic_create` prints a `[WARN]` line that names the value and says the run is staying on the compiled k = 3. A non-numeric string used to collapse through `atof` to 0 and turn the unwind off. It now warns and stays on k = 3. `0`, `1`, and `1 < k < 20` keep the Pass 46 behaviour. `README.md`, the function frame, `STATUS.md`, `GROK_BOT.md`, and the header comment now name that warning. The README and the function frame still match.

## Guard proof

The proof ran with no GPU load. The real helper passed: kernel 595.112.13, userspace 595.112.13, temperature 45 °C. A normal reading let `sleep 2` finish with exit 0.

| Case | Result | Exit |
|---|---|---|
| Real `once` | `[GUARD] driver kernel=595.112.13 userspace=595.112.13` and `temperature=45 C` | 0 |
| Normal `run -- sleep 2` | job finished | 0 |
| Stub mismatch at start | `[GUARD] temperature unreadable: Failed to initialize NVML: Driver/library version mismatch` | 1 |
| Stub `[N/A]` | `[GUARD] temperature unreadable: [N/A]` | 1 |
| Stub empty reading | `[GUARD] temperature unreadable: empty` | 1 |
| Stub 83 °C at start | `[GUARD] temperature=83 C >= 83 C; stopping` | 1 |
| Stub driver mismatch | `[GUARD] driver mismatch: kernel 595.112.13 userspace 595.112.07; refusing to start` | 1 |
| Stub mismatch during `sleep 20` | stopped the pid | 1 |
| Stub 83 °C during `sleep 20` | stopped the pid | 1 |

The proof log is `guard-proof.log`.

## Parser warning

One short Gold `run 2` at Z = 1.5 with `GPUTRONIC_I_UNWIND=0.5` printed:

```
[WARN] GPUTRONIC_I_UNWIND=0.5 is not 0, 1, or 1 < k < 20; staying on compiled k = 3
[I] i_unwind=3.0000
```

The scored compiled-default runs printed `[I] i_unwind=3.0000` and no `[WARN]` line. The unwind-off load step printed `[I] i_unwind=0.0000`.

## Load steps

The campaign ran from 15:49:09 to 15:58:08 local time. Every scored run admitted. `integral_on_rail` was 0. `plant=0`. Empty windows were 0. No scored run released to 82. Every scored plateau step was ±1 SM.

The two requested compiled load steps were both clean by the written rule, and they landed on two plants. Load-a `rate_ref` was 42,463,132. Load-b `rate_ref` was 46,810,320. The same-session unwind-off run stayed with load-b at 46,769,076. After the checks, three further compiled repeats, load-c, load-d, and load-e, stayed on the 40–42 million plant: 42,060,064, 40,266,252, and 40,100,600. Those three were also clean by the written rule. They are recorded below. They are not a second 46 million compiled repeat.

Load-a printed 8 silence hold-and-resume pairs. Load-b printed none. Load-off printed 4. Load-c printed 314. Load-d printed 141. Load-e printed 16. None released. Longest pulse gaps were 6370 µs, 6757 µs, 6796 µs, 7846 µs, 6888 µs, and 6725 µs.

| Run | Plant | `rate_ref` | n_ff | sms_per_u | Trailing 1 s stay, up / down | Trailing 100 ms stay, up / down | Peak Z | Trough Z | `sm_moves` |
|---|---|---|---|---|---|---|---|---|---|
| load-a, compiled k = 3 | 42.5 M | 42,463,132 | 53.3 | 34.6 | 1.000 s / 1.000 s | 2.907 s / 28.765 s | 1.7073 at 506 ms | 1.2859 at 77 ms | 1,784 |
| load-b, compiled k = 3 | 46.8 M | 46,810,320 | 55.7 | 29.3 | 3.103 s / 1.217 s | 6.744 s / 1.359 s | 1.7951 at 120 ms | 1.2740 at 74 ms | 1,800 |
| load-off, `I_UNWIND=0` | 46.8 M | 46,769,076 | 55.9 | 29.6 | 2.611 s / 3.121 s | 5.384 s / 5.919 s | 1.7995 at 278 ms | 1.2523 at 34 ms | 2,011 |

Load-a's 100 ms down stay of 28.765 s is a later excursion. The 1 s stay on that same run was 1.000 s.

The first plateau is 8–30 s. The 1.2 plateau is 32–60 s. The return plateau is 62–90 s.

| Run | Plateau | Continuous mean | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| load-a | 1.0, 8–30 s | 1.4739 | 70.1% | 51.36 (50–57) | 461 | 1 | 28,865,376 pulses/s | 30.27 |
| load-a | 1.2, 32–60 s | 1.4921 | 83.4% | 59.96 (57–62) | 409 | 1 | 28,505,052 pulses/s | 35.84 |
| load-a | 1.0, 62–90 s | 1.4685 | 71.8% | 50.68 (50–53) | 649 | 1 | 28,967,335 pulses/s | 30.37 |
| load-b | 1.0, 8–30 s | 1.4788 | 78.2% | 55.42 (53–58) | 468 | 1 | 31,712,474 pulses/s | 33.25 |
| load-b | 1.2, 32–60 s | 1.5050 | 81.5% | 65.70 (61–68) | 447 | 1 | 31,160,695 pulses/s | 39.18 |
| load-b | 1.0, 62–90 s | 1.4783 | 79.1% | 55.46 (53–58) | 554 | 1 | 31,721,970 pulses/s | 33.26 |
| load-off | 1.0, 8–30 s | 1.4798 | 76.7% | 55.40 (54–58) | 504 | 1 | 31,665,061 pulses/s | 33.20 |
| load-off | 1.2, 32–60 s | 1.5023 | 79.9% | 65.94 (61–69) | 529 | 1 | 31,192,012 pulses/s | 39.22 |
| load-off | 1.0, 62–90 s | 1.4677 | 69.5% | 55.85 (54–59) | 634 | 1 | 31,925,612 pulses/s | 33.48 |

Step-down detail after t = 60:

| Run | drop-5 | drop-10 | `|i|` cross 0.10 / 0.05 / 0.02 / 0 | 60.5–65.0 mean Z | Return mean Z / in band | Integral at t = 60 |
|---|---|---|---|---|---|---|
| load-a | 80 ms | 980 ms | 0.000 s / 0.123 s / 0.687 s / 1.843 s | 1.4665 | 1.4685 / 71.8% | −0.0707 |
| load-b | 80 ms | 820 ms | 0.902 s / 2.353 s / 9.196 s / 15.147 s | 1.4634 | 1.4783 / 79.1% | −0.1854 |
| load-off | 40 ms | 800 ms | 3.214 s / 6.954 s / never / never | 1.4230 | 1.4677 / 69.5% | −0.2083 |

On load-b the pulse rate rose on the first load-driven SM drop, from 32.15 M to 32.28 M pulses/s around that drop. Block-shedding lag is not the delay.

At the load-b trough, Ki 1.5 times the integral is −0.2618. P was +0.2224. The sum is −0.0394. At the unwind-off trough, Ki 1.5 times the integral is −0.3071. P was +0.2436. The sum is −0.0635. On this 46.8 million pair the leftover negative integral was still a little larger than the downward proportional term on both runs. The compiled unwind still brought the 1 s down stay to 1.217 s, against 3.121 s with the unwind off. From 60.5 s to 65.0 s, mean Z was 1.4634 compiled and 1.4230 with the unwind off. 25.3% of the compiled 10 ms samples in that window sat below 1.42. 61.3% of the unwind-off samples did.

Pass 46's compiled 46 million pair had 1 s down stay 1.054 s and 1.000 s, and drop-10 179 ms and 136 ms. Tonight's one 46.8 million compiled run kept the 1 s stay near 1.2 s, and drop-10 took 820 ms. Pass 46's unwind-off drop-10 took 6.053 s. Tonight's unwind-off drop-10 took 800 ms, while the Z crawl stayed: 1 s down stay 3.121 s, and 60.5–65.0 s mean Z 1.4230. Drop-10 alone does not describe this session. The compiled unwind still recovered Z faster than the unwind-off run on the same 46.8 million plant.

The later 40–42 million compiled repeats kept a 1 s down stay of 1.082 s, 1.000 s, and 1.000 s. Drop-10 was 240 ms, 1650 ms, and 1430 ms. Return-plateau means were 1.4920, 1.4913, and 1.4909. Those runs are a different plant from Pass 46 and from tonight's load-b.

| Run | `rate_ref` | 1 s stay down | drop-10 | 60.5–65.0 mean Z | Return mean Z / in band |
|---|---|---|---|---|---|
| load-c | 42,060,064 | 1.082 s | 240 ms | 1.4674 | 1.4920 / 78.8% |
| load-d | 40,266,252 | 1.000 s | 1,650 ms | 1.4731 | 1.4913 / 69.2% |
| load-e | 40,100,600 | 1.000 s | 1,430 ms | 1.4778 | 1.4909 / 68.2% |

## Flat hold

One 90 s full-pipe hold at Z = 1.5, compiled defaults. The scored window is 8 s to 90 s. `rate_ref` was 46,614,096. n_ff was 55.9. sms_per_u was 33.1. admit=1. `integral_on_rail=0`. `plant=0`. Empty windows 0. Longest pulse gap 7878 µs. Three silence hold-and-resume pairs, no release. The GAP line finished `silence=1 silence_now=0`.

| Hold | Continuous mean | Std | In 0.08 band | Count | SM moves | Max step | Rate | Counted TFLOP/s |
|---|---|---|---|---|---|---|---|---|
| compiled defaults | 1.4795 | 0.0664 | 77.0% | 55.17 (53–58) | 1,739 | 1 | 31,567,178 pulses/s | 33.10 |

Z ran from 1.38287 to 1.79725. The printed STATS mean Z was 1.4795, count 53..58, `sm_moves` 1,868. Pass 46's compiled hold sat at 1.4831, 71.9% in band, with 2,332 tick moves. Tonight's hold sat near the same mean, with a higher in-band share and fewer moves. Every scored step stayed ±1 SM.

## Checks

The checks command Z = 1.5. Gain, slew, and unwind env vars were unset. The gate number is the CHECK mean. `z_cont` is the continuous mean. In-band share is the share of the last `n_cont` ticks inside the 0.08 band.

| Check | Result | CHECK mean | Continuous mean | In 0.08 band | Closed rate |
|---|---|---|---|---|---|
| Gold | PASS | 1.451 | 1.465 | 87.7% | 377,118.4 pulses/s |
| Transfer | PASS | 1.440 | 1.465 | 87.4% | 176,765.9 pulses/s, 5.7923 GFLOP/s |
| Episode | PASS | 1.448 | 1.470 | 83.3% | 439,457.1 pulses/s, 14.4001 GFLOP/s |

Gold free-run was 551,148.0 pulses/s. Transfer free-run was 255,990.0 pulses/s, 8.3883 GFLOP/s. Episode free-run was 646,599.8 pulses/s, 21.1878 GFLOP/s. Gold dyno R² was 0.9946. Transfer R² was 0.9960. Episode R² was 0.8536. All three checks finished with `plant=0`, empty windows 0, `integral_on_rail=0`, and no silence line. Gold side count matched the mapped pulses, `gap=0`. Longest pulse gap was 5050 µs on Gold, 5901 µs on Transfer, and 6187 µs on Episode. Every scored check step was ±1 SM.

Against the 1.5 request, the continuous means were Gold 1.465, Transfer 1.465, and Episode 1.470.

Pass 46's matched-driver recheck on this same 595.112.13 driver had continuous means 1.481, 1.481, and 1.485, with in-band shares 80.8%, 78.4%, and 69.7%. Tonight's continuous means sit about 0.015 further under 1.5, and the in-band shares are higher. The gates still passed. Free-run rates tonight were higher than that recheck: Gold 551,148 against 482,277 pulses/s, Transfer 255,990 against 229,166, Episode 646,600 against 598,122. Z is formed from each run's own `rate_ref`, so the continuous-mean comparison still holds. The absolute pulse rates are not the same light-check plant as the recheck.

The Gold, Transfer, and Episode result files in `results/` are these checks.

## Power, clocks, silence, and plant change

| Run | Power | Die | SM clock |
|---|---|---|---|
| load-a | 183.6 W (64.3–204.6) | 46–62 °C | 2,835–2,895 MHz |
| load-b | 190.7 W (122.2–216.5) | 51–64 °C | 2,835–2,895 MHz |
| load-off | 190.7 W (128.0–218.9) | 52–65 °C | 2,835–2,887 MHz |
| hold, compiled | 186.7 W (62.9–218.8) | 51–65 °C | 2,835–2,895 MHz |
| Gold check | 69.8 W (62.9–72.1) | 46–51 °C | 2,895 MHz |
| Transfer check | 67.9 W (57.6–69.3) | 43–46 °C | 2,895 MHz |
| Episode check | 67.2 W (57.6–68.3) | 41–43 °C | 2,895–2,910 MHz |

When the campaign logger stopped, the card was at 41 °C. After the extra 40–42 million load steps the driver was still 595.112.13 on both `nvidia-smi` and `/proc/driver/nvidia/version`, the display was still Enabled, and the link was still gen 3 x16.

The campaign helper read a temperature on every run. No `[GUARD]` stop printed. No scored run printed `[PLANT]`. Every scored run printed `plant=0` and `integral_on_rail=0`. Empty windows were 0.

## What this says

The landed controller still runs on driver 595.112.13 with the env vars unset. Unset prints `i_unwind=3.0000`. A bad unwind value now prints a `[WARN]` line and stays on k = 3. The temperature stop now fails closed: an unreadable reading stops the job, and a driver mismatch refuses to start.

The two requested compiled load steps were clean, and they landed on two plants. The 46.8 million compiled run kept a 1 s down stay of 1.217 s. The same-session unwind-off run put the Z crawl back: 1 s down stay 3.121 s, and 60.5–65.0 s mean Z 1.4230. Drop-10 on that 46.8 million pair was 820 ms compiled and 800 ms with the unwind off, so this session's count drop is not the Pass 46 drop-10 split. The Z recovery still separates the two laws.

The 90 s hold sat at mean Z 1.4795, 77.0% in band, ±1 SM. The three checks passed. Continuous means against 1.5 were Gold 1.465, Transfer 1.465, and Episode 1.470.

Something moved on the new driver, and it is the plant group and the drop-10 timing, not a failed gate. The compiled hold and the three checks still hold Z near 1.47–1.48. A second 46 million compiled load step did not appear after the checks. The later compiled repeats stayed on the 40–42 million plant.

This branch is ready for review. `main` stays at `e0583cb`. This branch is not merged.

## Looking ahead

The competing-GPU-load test should come first. Every scored result so far has had the GPU otherwise idle, and the open aim is still whether an SM the command turned off is actually free. A faster loop on an idle card does not answer that.

The loop rate cannot usefully go much below the 1 ms command cache and the 1 ms pulse publish. The host already wakes about every 10 µs, but the kernel sees `active_sms` through the cache, and a count change takes effect in well under 2 ms. On tonight's runs the longest control-tick interval was 5–8 ms, the same size as the longest pulse gap. Scheduler stalls of several milliseconds already dominate anything finer than about 1–2 ms. The fourteenth pass found that 4 ms and 2 ms windows multiplied SM moves and chased the plant wave. The forty-first pass found a 2 ms window too noisy to keep. Tonight's remaining step-down time is about a second of Z recovery, not an 8 ms sighting delay. A faster window would spend that gain on chatter unless a quieter command rule comes with it.
