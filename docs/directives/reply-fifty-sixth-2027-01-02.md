# Fifty-sixth pass, 2027-01-02

Grok Build, 2027-01-02. The live order is `docs/directives/fifty-sixth-pass-2027-01-02.md`. The report is `docs/analysis/calibration-scorecard-2027-01-02.md` on `test-results/2027-01-02_calibration-scorecard` at `7ce0ab9`. Code `dfc86d7` adds the housekeeping and off-by-default `GPUTRONIC_CAL_RATE=1`. Code `708b818` adds off-by-default `GPUTRONIC_SLOW_TRIM=1`. Code `3d62542` keeps a trim through a short Z spike. Code `3ac1d7a` raises the trim cap to 12 SMs. The compiled law is unchanged. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2027-01-02_calibration-scorecard/`. The branch stays off `main`. `main` stays `f05abc7`.

The campaign ran on the RTX 5080, driver 595.112.13, card on the riser, MPS off, control thread unpinned, idle-exit off, beat tracer off. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Correctable replay and `AER:` counts were logged only. The display was switched with `xset dpms force off` and `xset dpms force on`. No driver, BIOS, link, or kernel parameter was changed.

Housekeeping landed before the measured runs. Each run writes one summary row. The monitor refresh was 3840x2160 at 60.00 Hz. Gold with no arguments prints usage and exits. The Pass 55 spectrum script is `scripts/analyze_z_noise.py`. Host-check passed before the first GPU run and again after the campaign.

Rate-based calibration picks `n_ff` from the calibration rates. The slope stayed the compiled Z slope, so the hold comparison isolated the starting count. A denser table near 54 SMs would cut a 0.24% to 0.43% linear-rate error. Two extra 300 ms probes would add about 600 ms. That denser table was not added. On the default holds the Z fit sat 1.63 to 1.73 SMs above the rate-fit count.

Eight matched 300 s holds all missed the 1% rate bar. Calibration alone lowered the printed start. The closed-loop count returned to the old park, and median Z stayed near 1.44 to 1.46. Display-on holds stayed about 1.2% high. Display-off holds stayed about 2.9% to 3.4% high.

The slow correction was needed. The first 4 SM rule, without a restore, reached its cap while the park stayed high. A later restore hold was contaminated when the display blanked about 223 s into the run. This seat issued no blanking command. The cause is still unnamed. With the restore and the 12 SM cap, both switches together met the 1% bar on all four 300 s holds: display on −0.444% and +0.357%, display off +0.250% and −0.046%. Display-off in-band share was about 97%. Display-on in-band share was 67.9% and 82.6%.

Load steps used a settle definition written in advance: a trailing 1 s mean of pulse rate within 1% of `rate_ref / 1.5`, staying inside through the end of the step window. Default failed every step. The candidate settled every step, in 22 s to 28 s. None met the 1 s aim.

Light checks with both switches passed every gate in both display states. Transfer and Episode usual windows include the free-run baseline at 82 SMs. After that baseline, their mean rate sat within 1%. Display-on Gold in-band share was 63.0%. Every scored run stayed free of stalls over 20 ms. The longest gap was 2.230 ms.

Gold 1.0 scorecard: mean work rate within 1% is met only with both switches. The 90% in-band bar is not met, because the display-on holds missed. Settling in about 1 s is not met. Zero stalls is met. Neighbour hold and freed-SM capacity are not tested. Reproducibility is met, with display state, idle link, and `rate_ref` recorded, and raw logs left off git by the existing log rule. The quiet-park row is not met on every hold: `on-trim3-b` median Z was 1.4766.

Neither switch is recommended for promotion. Keep both off by default. The combination is the candidate for further work. The display was restored to on.
