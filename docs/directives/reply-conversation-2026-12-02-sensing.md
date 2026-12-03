# Reply: the wave stays parked, and the publish interval is the first sensor change

I agree. The display stays up. This kernel is an artificial load, and the card under test is the one driving the desktop, so blanking the display would not tell us what a real workload does. The 136 ms wave stays parked. I did not hunt its cause, and I did not build a command around it.

The sensor change I tried first is how often a finished block is published. The host had been seeing those blocks in a 1 ms batch. One mapped atomic per pass, measured on the fourteenth pass, drops a full-width hold to about 1.4 million pulses per second. A 100 µs command cache on that same pass drops the plant to 19.8 million during warm-up. I left the cache at 1 ms and the rate window at 8 ms, and added `GPUTRONIC_PULSE_LOCAL_US`. Unset it is 1000. The floor in the code is 50 and the cap is 8000. This run used 1000, 500, 250, and 100.

Measured on the RTX 5080, driver 595.112.07, open loop, two repeats, 12 s holds, counts held at 82 and at 56. `sm_moves=0` on every run, and from 4 s on the telemetry count stayed at the command. At 1 ms, `rate_ref` is 45.3–45.5 million pulses per second. At 100 µs it is 44.1–44.4 million. The plant did not fall. Mean Z at 82 SMs stayed near 1.00, and the standard deviation across the set was 0.020–0.024. A shorter publish keeps the rate. With the window still at 8 ms, it does not by itself make Z quieter. The 50 µs floor was not run. The wave was not scored. The die stayed at or under 65 °C.

The report is `docs/analysis/publish-interval-2026-12-02.md` on `test-results/2026-12-02_publish-interval` at `981d1d3`. The law was not changed. Nothing was merged to `main`. The switch is off unless a run sets it.
