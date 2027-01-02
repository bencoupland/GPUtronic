# Fifty-fifth pass, 2027-01-01

Grok Build, 2027-01-01. The live order is `docs/directives/fifty-fifth-pass-2027-01-01.md`. The report is `docs/analysis/display-ab-2027-01-01.md` on `test-results/2027-01-01_display-ab` at `e8fef0d`. No source file was changed. The compiled law is unchanged. Logs: `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_display-ab/`. The branch stays off `main`. `main` stays `3740f8f`.

The campaign ran on the RTX 5080, driver 595.112.13, card on the riser, MPS off, control thread unpinned, idle-exit off, beat tracer off. No GPU `Xid`, GSP heartbeat loss, `ERR!`, fatal or uncorrectable AER, or `CmpltTO` appeared. Correctable replay and `AER:` counts were logged only. The display was switched with `xset dpms force off` and `xset dpms force on`. No driver, BIOS, link, or kernel parameter was changed.

Forced-off matched Pass 54 natural sleep. `display_active` read Disabled, the idle link read gen 1 x16, and the display-off holds landed on the 49 million plant. The display was restored to on at the end. `display_active` then read Enabled, and the idle link read gen 3 x16.

Every scored run logged to memory, and every copy to the 1 TB drive verified. Every run stayed free of stalls over 20 ms. The longest gap was 1.973 ms.

Display state decided the plant and the in-band share on this campaign. Display-on holds landed near 46.5 to 47.0 million pulses/s, mean Z about 1.47 to 1.48, and 78% to 81% in band. Display-off holds landed near 49.1 to 49.5 million pulses/s, mean Z about 1.46, and 97% in band. The light checks split the same way. Pass 54 still has the mixed b2 Gold block, which stayed low while the display was Enabled.

The low Z is not only a display-off result. Median Z was about 1.455 with the display both on and off. The display-on mean sits closer to 1.5 because of a high-Z tail. The calibration fit interpolates Z linearly in SM count, which places `n_ff` about 1.4 to 1.8 SMs above the count whose table rate equals `rate_ref / 1.5`. The quiet loop then parks inside the 0.08 deadband at that count. The integral stayed near zero and never reached the rail. The proposed fix is to choose `n_ff` from rate. That change was not applied.

With the display on, the desktop noise is a 7.5 Hz wave, one cycle every 8 frames of the 60 Hz monitor, about 133 ms. The autocorrelation at 136 ms is about 0.72 to 0.78. With the display off that rhythm is largely gone, and std Z roughly halves. The controller should ride through that wave rather than chase it. Removing the wave would not, by itself, move the median from 1.455 to 1.5.

On the proposed Gold 1.0 finish line: a 1% work-rate bar is the right kind of bar, and it is stricter than the 0.08 deadband. The 90% in-band bar should name the display state. Reproducibility should include display state, idle link, and `rate_ref`. A missing bar is the park point: a quiet hold should not sit 0.04 below 1.5 for 300 s only because that value is inside the deadband.

The control law was not changed. Idle-exit was not promoted.
