# Why the final-binary CHECK means sat near 1.42, 2026-12-24

Branch `test-results/2026-12-23_plant-wait`, started from the thirty-second result `fb3d16a`. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-23_plant-wait/`, and the earlier same-day checks in `/media/dad/1TB HDD/GPUtronic-logs/2026-12-23_plant-gaps/`. The card is an RTX 5080, driver 595.112.07. The display stayed Enabled. The card stayed on the riser. PCIe stayed gen 3 x16. No new GPU run was started. The law, Kp 0.55, Ki 0.08, and the 0.08 deadband were not changed.

The thirty-third pass asked for a reading of the logs already on the machine. On the final binary the three checks passed, and their CHECK means sat under the 1.5 request: Gold 1.422, Transfer 1.417, Episode 1.426. The short-hold runs ended near 1.42 as well. The same checks had not always printed means that low.

The numbers below are from those logs. The CHECK mean is not a continuous average of the closed loop. Gold averages 16 samples of `z_hat`, one at each 1 Hz print from t = 5 s through t = 20 s. Transfer and Episode average 17 samples, each taken after a 200 ms pulse window, starting at the t = 4 s print. The CSV records `z_hat` on every control tick. Both numbers are reported here.

## The final-binary loop held a little under 1.5

On the final Gold check, the 16 printed samples ran from 1.399 to 1.446 and averaged 1.422. Over the same span the continuous trace averaged 1.453. The 1 s means stayed between 1.443 and 1.460. The count sat at 51 or 52 SMs, mean 51.66. The integral rose slowly from about 0.10 to 0.43. Z did not drift down, and it did not wander across the request. It held steadily a little under 1.5. The CHECK samples landed on the low side of that hold.

The same split is on the other two final checks.

| Check | CHECK mean | Continuous mean | Count | `rate_ref` | Continuous rate |
|---|---|---|---|---|---|
| Gold | 1.422 | 1.453 | 51.66 SMs | 564,025 pulses/s | 388,658 pulses/s |
| Transfer | 1.417 | 1.443 | 54.11 SMs | 256,005 pulses/s | 177,633 pulses/s |
| Episode | 1.426 | 1.452 | 26.03 SMs | 684,771 pulses/s | 472,430 pulses/s |

The continuous Transfer window is 6 s to 24 s of that closed-loop CSV. The continuous Episode window is the same. Both traces stayed near 1.44 to 1.46 after the settle. Transfer's 1 s means ran from 1.416 to 1.464. Episode's ran from 1.446 to 1.459. Neither continuous trace sat at 1.42.

`rate_ref` divided by the continuous rate matches the continuous Z: Gold 1.451, Transfer 1.441, Episode 1.449. The closed rate is the rate that belongs with a Z a little under 1.5. It is not a collapsed plant. All three checks finished with `plant=0` and empty windows 0.

Z moves on a shorter scale than the CHECK sample. On the final Gold check, the 50 ms before each printed sample averaged 1.428, and the 50 ms after it averaged 1.455. One sample can sit near 1.42 while the surrounding second sits near 1.45.

## The earlier checks show the same split

The CHECK mean and the continuous mean do not move together. A CHECK mean near 1.45 can come from a continuous trace near 1.42, and a CHECK mean near 1.42 can come from a continuous trace near 1.45.

| Run | CHECK mean | Continuous mean | Count | `rate_ref` | Continuous rate |
|---|---|---|---|---|---|
| Plant-gaps Gold | 1.451 | 1.447 | 51.75 SMs | 551,467 pulses/s | 381,627 pulses/s |
| Start-of-pass Gold | 1.449 | 1.422 | 52.49 SMs | 548,818 pulses/s | 386,716 pulses/s |
| Middle Gold, after the first rebuild | 1.470 | 1.444 | 51.71 SMs | 543,694 pulses/s | 377,169 pulses/s |
| Final Gold | 1.422 | 1.453 | 51.66 SMs | 564,025 pulses/s | 388,658 pulses/s |
| Plant-gaps Transfer | 1.477 | 1.452 | 54.24 SMs | 242,432 pulses/s | 167,225 pulses/s |
| Start-of-pass Transfer | 1.518 | 1.479 | 56.36 SMs | 268,398 pulses/s | 181,850 pulses/s |
| Middle Transfer | 1.434 | 1.435 | 55.21 SMs | 256,651 pulses/s | 179,139 pulses/s |
| Final Transfer | 1.417 | 1.443 | 54.11 SMs | 256,005 pulses/s | 177,633 pulses/s |
| Plant-gaps Episode | 1.424 | 1.450 | 26.07 SMs | 683,225 pulses/s | 471,657 pulses/s |
| Start-of-pass Episode | 1.467 | 1.455 | 25.85 SMs | 674,803 pulses/s | 464,662 pulses/s |
| Middle Episode | 1.485 | 1.460 | 28.25 SMs | 661,082 pulses/s | 453,402 pulses/s |
| Final Episode | 1.426 | 1.452 | 26.03 SMs | 684,771 pulses/s | 472,430 pulses/s |

The Gold continuous means on these four runs are 1.447, 1.422, 1.444, and 1.453. The start-of-pass Gold check is the one whose continuous trace sat near 1.42. Its CHECK mean was 1.449, because the later samples caught a stretch near 1.56 to 1.60. The final Gold CHECK mean is the low one, and its continuous trace is the high one.

Episode is the clearest case. The four continuous means are 1.450, 1.455, 1.460, and 1.452. The CHECK means are 1.424, 1.467, 1.485, and 1.426. The plant-gaps Episode CHECK of 1.424 was already a low sample of a loop whose continuous mean was 1.450. The final Episode check repeated that.

Transfer is the one check whose continuous mean also moved. The start-of-pass Transfer run sat near 1.48, with `rate_ref` 268,398 pulses/s and the count near 56 SMs. The final Transfer run sat near 1.44, with `rate_ref` 256,005 pulses/s and the count near 54 SMs. That is a lower hold, still a little under 1.5. The CHECK mean of 1.417 is lower again than that continuous hold.

The count, `rate_ref`, and the rate do differ from run to run, and they set the continuous Z. They do not show a final-binary plant that the earlier checks did not have. On the Gold checks, the count stayed near 52 SMs. At 51 SMs the final Gold rate was 391,073 pulses/s and Z was 1.443. The start-of-pass Gold rate at 51 SMs was 404,044 pulses/s and Z was 1.359, and that run spent less of the window at 51. The SM clock does not separate the runs. Busy samples sat between 2,887 and 2,917 MHz on the plant-gaps checks, the start-of-pass checks, the middle checks, and the final checks. The die stayed between 32 °C and 55 °C.

## The short-hold runs are a different hold

The three 600 µs runs cleared the hold inside the 4 s wait. They ran on the start-of-pass binary, before the re-admission switches. After the clear, the continuous last 10 s really did sit near 1.42.

| Run | Last 10 s, mean Z | In band | Count | `rate_ref` | Rate | Integral at the end |
|---|---|---|---|---|---|---|
| clear 2.0 s, a | 1.4183 | 31.6% | 53.2 SMs | 568,095 pulses/s | 401,153 pulses/s | −0.101 |
| clear 2.0 s, b | 1.4240 | 31.8% | 55.9 SMs | 589,677 pulses/s | 414,803 pulses/s | −0.523 |
| clear 3.0 s | 1.4195 | 35.5% | 54.3 SMs | 599,238 pulses/s | 422,874 pulses/s | −0.346 |

During the hold, Z sat near 2.6 and the integral went to about −1.3 to −1.5. A negative integral raises the count, because the command is `n_ff` minus the PI correction. After the clear, Z returned toward 1.4 within about a second, but the integral was still near −1.3. Over the rest of the 20 s run the integral unwound toward zero and the count eased down by about 2 SMs. The last 10 s still carried that leftover. On the 3.0 s clear, the last two full seconds reached 1.455 and 1.457, and the integral was still −0.35 when the run ended.

The final Gold check did not take that excursion. Its last 10 s averaged 1.456, with 79.2% of samples inside the 0.08 band, the count at 51.6 SMs, and the integral at +0.436. The short-hold last 10 s and the final Gold check do not behave the same way. The short holds are closer to the start-of-pass Gold check, whose continuous mean was 1.422, and even there the cause is different: the short holds still had a negative integral from the test hold.

The thirty-second report compared the short-hold last-10 s means with the final Gold CHECK mean of 1.422. Those two numbers are close, and they are different statistics. The short-hold figure is a continuous mean. The Gold CHECK figure is 16 samples. The continuous final Gold hold was 1.453.

## What this says

The ordinary closed loop on the final binary did not sit at Z = 1.42. The continuous traces held a little under 1.5: Gold 1.453, Transfer 1.443, Episode 1.452. The CHECK means near 1.42 are the sparse samples of those holds. The same sampling put the plant-gaps Episode CHECK at 1.424 while that continuous trace sat at 1.450, and it put the start-of-pass Gold CHECK at 1.449 while that continuous trace sat at 1.422.

The short-hold runs, after the clear, did sit near 1.42. That is the leftover integral from the hold, on a 20 s run that ended before the integral finished unwinding. It is not the final-binary Gold check.

No new GPU run was needed. The logs already separate the CHECK sample from the continuous hold. Nothing in this reading asks for a gain change, and the plant-change law stays as it is on `fb3d16a`.

If a later pass wants the gate number to describe the hold, the continuous window can be printed beside the CHECK mean. That is a proposal. It is not a change made here.

## What this does not show

This reading does not remeasure the plant-change cases. Those remain the thirty-second results: a change that ended inside the wait came back toward Z = 1.5, and a change still present when the wait ended was caught.

The CHECK sample is still the gate number the checks print. This note does not change that gate.
