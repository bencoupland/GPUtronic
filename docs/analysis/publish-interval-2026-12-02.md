# Publish interval, 2026-12-02

Measured on the RTX 5080. Driver 595.112.07, PCIe 3.0 x16, the card still on the riser. The question was whether the host can be shown finished blocks more often than once a millisecond without the plant falling apart. The display was left as it was. The 136 ms wave was not scored.

`GPUTRONIC_PULSE_LOCAL_US` is a test switch, off unless `GPUTRONIC_PULSE_LOCAL=1`. Unset keeps 1000 µs. The floor is 50 µs and the cap is 8000 µs. This run used 1000, 500, 250, and 100. The command cache stayed at 1000 µs. The rate window stayed at 8 ms. Full-pipe body: acc 32, 512 rounds, 512 threads, work-load on. Open loop, `noise`, 12 s, two repeats, counts held at 82 and at 56. `sm_moves=0` on every run. From 4 s on, the telemetry count stayed at the commanded value. No 83 °C stop. The hottest reading between runs was 65 °C.

`rate_ref` is the full-width calibration, in millions of pulses per second.

| Publish | 82 SM, two repeats | 56 SM, two repeats |
| --- | --- | --- |
| 1000 µs | 45.49, 45.29 | 45.47, 45.43 |
| 500 µs | 45.07, 45.19 | 45.32, 45.25 |
| 250 µs | 44.63, 43.82 | 43.68, 44.66 |
| 100 µs | 44.24, 44.31 | 44.43, 44.11 |

The 1 ms publishes sit at 45.3–45.5 million. The 100 µs publishes sit at 44.1–44.4 million. That is a few percent, and it is not a collapse. A 100 µs command cache on the fourteenth pass dropped the plant to 19.8 million during warm-up. Turning the local batch off dropped a full-width hold to about 1.4 million. Neither of those happened here. The cache was the plant change. The publish interval, down to 100 µs, was not.

Mean Z at 82 SMs stayed at 1.000–1.020. Standard deviation there was 0.020–0.024, slightly smaller at the shorter intervals and not a different sensor. Mean Z at 56 SMs stayed at 1.42–1.46, which is the same count doing less of the full-width rate. Logs are in `/media/dad/1TB HDD/GPUtronic-logs/2026-12-02_publish-interval/`. `host-check` passed. The law files were not changed. The 50 µs floor was not run.
