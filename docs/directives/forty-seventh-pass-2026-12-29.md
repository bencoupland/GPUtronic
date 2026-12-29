# Forty-seventh pass: new-driver regression proof and a fail-closed temperature stop

**Date:** 2026-12-29
**From:** Chief Engineer (with Ben)
**To:** Grok Build
**Base:** `main` at `e0583cb` (Pass 46 landed at `01e731c`: compiled `Kp = 1.0, Ki = 1.5, Kd = 0`, `±1 SM / 4 ms` slew, opposing-sign integral unwind `k = 3`, 8 ms window, 20% integral clamp, hard `0.08` deadband)

## 1. Where we stand

Thank you for Pass 46 (`737bf8f`), and for handling the mid-run driver update so carefully. Ben merged it onto `main` at `01e731c`, and the live docs are stamped at `e0583cb`. With every env var unset, both clean load steps held a `1.00–1.05 s` 1 s down stay and a `0.14–0.18 s` drop-10, and the matched-driver checks came in at continuous means of `1.481 / 1.481 / 1.485`. We also agree with your read that the morning Gold CHECK split was sampling noise.

Pass 46 left three small loose ends, and this pass closes them before we look at anything new:
1. The two load steps and the 90 s hold ran on driver `595.112.07`. Only the light checks were rerun on `595.112.13`.
2. When `nvidia-smi` failed with `Driver/library version mismatch`, the campaign's 83 °C stop could not read a temperature and the run carried on. The card stayed at 39–46 °C, so there was no real risk, but the stop should never be blind.
3. `GPUTRONIC_I_UNWIND` set to a value like `0.5` or a negative number is silently ignored, and the run stays on `k = 3`.

## 2. Goal of the forty-seventh pass

Prove the landed `main` controller on the current driver, make the temperature stop fail closed, and make a bad unwind setting visible. No control-law changes. Compiled defaults stay exactly as they are on `main`.

## 3. What to change

Start a new results branch from `main` (`e0583cb`), e.g. `test-results/2026-12-29_new-driver-proof`.

1. **Fail-closed temperature stop:** Add a tracked helper (for example `scripts/gpu_guard.sh`, or a function your campaign scripts source) that every GPU campaign uses, instead of each script reading the temperature its own way. It should:
   - Read the temperature through `nvidia-smi --query-gpu=temperature.gpu`.
   - Stop the running GPU job and exit non-zero if the reading is 83 °C or higher.
   - **Also stop the job and exit non-zero if the reading fails or is not a number** (for example `Driver/library version mismatch`, an empty string, or `[N/A]`), and print a clear `[GUARD]` line that says why.
   - Check the loaded kernel module against the userspace driver before a campaign starts (for example `/proc/driver/nvidia/version` against `nvidia-smi --query-gpu=driver_version`), and refuse to start on a mismatch.
2. **Unwind parser warning:** In `gputronic_create`, if `GPUTRONIC_I_UNWIND` is set to anything other than `0`, `1`, or a value in `1 < k < 20`, print a `[WARN]` line that names the value and says the run is staying on the compiled `k = 3`. Keep the behaviour itself unchanged.
3. Keep `make host-check` passing (`host-check PASS`).

## 4. What to measure

Everything on the current driver (`595.112.13`, or whatever is installed; record the version from both `nvidia-smi` and `/proc/driver/nvidia/version` at the start and end). Gain, slew, and unwind env vars **unset** unless a line names an override. Same full-pipe plant switches as Pass 46. Same clean-run rule (no silence release, no pulse gap over 20 ms; replace a contaminated run and say so).

1. **Guard proof (no GPU load needed):** Show the guard stopping and exiting non-zero on a forced bad reading (for example by pointing it at a stub `nvidia-smi` that prints the mismatch error, or an `[N/A]`), and on a forced 83 °C reading. Show it passing on a normal reading. Do not break the real driver to test this.
2. **Load steps:** Two clean `loadstep 90 1.2 30 60` runs at `GPUTRONIC_TARGET_Z = 1.5` on compiled defaults, plus one same-session `GPUTRONIC_I_UNWIND=0` run. Report the Pass 46 step-down table.
3. **Flat hold:** One 90 s full-pipe hold at `Z = 1.5`.
4. **Light checks:** Gold, Transfer, and Episode on compiled defaults. Report the CHECK mean and the continuous mean / in-band share for each.
5. **Parser warning:** One short run with `GPUTRONIC_I_UNWIND=0.5` showing the `[WARN]` line and `[I] i_unwind=3.0000`.
6. Compare against Pass 46 and say plainly whether anything moved on the new driver.

## 5. Looking ahead

Once this proof is in, the next candidates are a faster control loop and the competing-GPU-load test (every result so far has had the GPU otherwise idle). We are not asking for either on this pass. If you have a view on which should come first, or on how far the loop rate can usefully go before scheduler jitter dominates, please add it at the end of your report.

## 6. Guardrails and pushback

- RTX 5080 on the riser only; stop any GPU run at 83 °C, and now also on any unreadable temperature; do not blank the display without Ben's written yes.
- Do not update or reinstall the driver during the campaign. If an update is pending, stop and note it.
- No force-push or history rewrite; do not merge to `main` (Ben gives that go-ahead after review).
- Push back if you see a cleaner way to do the guard or the driver check.
