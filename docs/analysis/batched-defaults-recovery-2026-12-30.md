# Fiftieth-pass recovery, 2026-12-30

This note is the recovery report asked for by `docs/directives/fiftieth-pass-recovery-2026-12-30.md` (`c537445`). The Pass 50 order itself is `docs/directives/fiftieth-pass-2026-12-30.md` (`0a4bea0`). Base is `main` at `fa58944`.

The recovery order says: if Step 0 points at the GPU itself, an `Xid` or `NVRM` fault, stop after Step 0 and report before running anything else. The previous boot has those faults. No GPU run was started this morning. The remaining Pass 50 measurements were not resumed.

Numbers below that come from last night's logs were measured on the RTX 5080. Nothing in this note is a new hardware measurement from after the reboot, except the driver, temperature, MPS, and PCIe readings taken while writing it.

## Cause

The machine locked because the RTX 5080 stopped answering. The first GPU fault is at 04:40:35, on `gputronic_gold` pid 233465, during the third no-MPS hold, `hold-default-b`. MPS was not running. The two holds before it, default idle and idle-exit, had finished cleanly.

The desktop clock stuck at 04:40 matches that first `Xid`. The campaign process kept writing until 04:43. The kernel kept logging until the hard reboot. The last journal line of that boot is 10:12:35. The new boot started at 10:14:05.

There was no hung-task, soft-lockup, oops, or machine-check line.

### Xid and NVRM lines

Quoted in full from `journalctl -b -1 -k`:

```
Dec 30 04:40:35 dad-desktop kernel: nvidia 0000:05:00.0:    [14] CmpltTO                (First)
Dec 30 04:40:35 dad-desktop kernel: NVRM: GPU at PCI:0000:05:00: GPU-acf8245c-91d0-b816-f037-7c6e4e2f65bf
Dec 30 04:40:35 dad-desktop kernel: NVRM: GPU Board Serial Number: 0
Dec 30 04:40:35 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 39, pid=233465, name=gputronic_gold, CCMDs channel 0x00000006 0000cab5
Dec 30 04:40:40 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 109, pid=233465, name=gputronic_gold, channel 0x00000006, errorString CTX SWITCH TIMEOUT, Info 0x64006
Dec 30 04:41:20 dad-desktop kernel: NVRM: GPU0 _kgspIsHeartbeatTimedOut: Heartbeat timed out, currentTimeMs 3334550758 heartbeat 282463099 heartbeatWithOffsetMs 3334505708 diff 45050 timeout 5200
Dec 30 04:41:20 dad-desktop kernel: NVRM: GPU0 _kgspClassifyGspTimeout: =============== GSP-RM unresponsive ==================
Dec 30 04:41:20 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 119, pid=233465, name=cuda-EvtHandlr, Timeout after 45s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 354404 (0x83de030c 0x12d8).
Dec 30 04:42:05 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 119, pid=1637, name=nvidia-modeset/, Timeout after 45s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 354405 (0x20802801 0x4).
Dec 30 04:42:50 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 119, pid=1637, name=nvidia-modeset/, Timeout after 45s of waiting for RPC response from GPU0 GSP! Expected function 76 (GSP_RM_CONTROL) sequence 354406 (0x20800a6a 0x0).
Dec 30 04:42:51 dad-desktop kernel: NVRM: Xid (PCI:0000:05:00): 154, GPU recovery action changed from 0x0 (None) to 0x1 (GPU Reset Required)
```

`Xid 109` then repeated about every 4 to 5 seconds through 04:42:49. The previous-boot kernel log contains 35 `Xid` lines. After 04:42:51 the driver kept printing `NV_ERR_RESET_REQUIRED` and `RC watchdog: GPU is probably locked!` until the reboot. The same watchdog lines were still printing at 10:12 this morning.

The recovery order's `tail -n 80` of the `NVRM|Xid|...` grep only shows this morning's reset-required spam, because the earlier `Xid` lines are followed by hours of the same fault. The first faults are the 04:40 lines above.

Last night's seat note `GPU-LOCK.txt` put the first `Xid 109` at 04:42:18. The journal puts the first `Xid` at 04:40:35. This report uses the journal.

### What the hold was doing

`hold-default-b` started at 04:35:35. It was a 300 s full-pipe hold, default idle, new pulse and cache defaults, MPS off, `Z = 1.5`. `rate_ref` was 46,399,772 pulses/s. Through t=299 s the count was 54 to 57 and `Z_hat` was still near 1.45.

At the end of the 300 s the log shows two silence releases to 82:

```
[SILENCE] state=1 gap_s=0.002 tail_s=0.007 n=55 integral=-0.0008
[SILENCE] state=2 gap_s=0.040 tail_s=0.007 n=82 integral=0.0000
[SILENCE] state=0 gap_s=0.050 tail_s=0.050 n=82 integral=0.0000
[SILENCE] state=1 gap_s=0.002 tail_s=0.050 n=81 integral=-0.0011
[SILENCE] state=2 gap_s=0.053 tail_s=0.050 n=82 integral=0.0000
[TEL] t= 300s | Z_raw=1.835 Z_hat=1.835 dZ=0.000 | Zc=1.835 Zt=0.000 sel=cuda | rate=25283604 rate_t=0 | n= 82 | hz~17807 | pulses=9425465888
```

That last telemetry line is the last line of `hold-default-b-gold.txt`, written at 04:40. The CSV ends mid-row at `300.037994,1.835`. The process did not print `Stopped cleanly`. The hold wrapper then saw the same telemetry line unchanged and printed `FREEZE`. `timeout` returned 124 at 04:42:52. The next three holds each failed in 2 s with `cudaSetDevice failed: no CUDA-capable device is detected`. MPS start then failed. `nvidia-smi` needed a reset.

The two finished holds did not take that silence release. `hold-default-a` printed 70 silence holds and 0 releases. `hold-exit-a` printed 5 silence holds and 0 releases. `hold-default-b` printed 19 silence holds and 2 releases, both at the 300 s stop.

A persistent kernel that does not leave the GPU is enough to produce `Xid 109`. The same second also has a PCIe completion timeout, `CmpltTO`. The stop path and the riser link are both in the log. This note does not pick one of those as the only cause.

### PCIe, already noisy before Pass 50

Correctable AER on this riser started on the previous boot at 16:30:30 on 29 December, long before Pass 50. The previous-boot kernel log has 57,832 `AER:` lines before 04:19, and 8,241 more from 04:19 to 04:40. Pass 49 finished on that same boot. AER by itself did not lock the machine.

After this morning's reboot, with only the desktop on the GPU, the current boot already had 2,945 `AER:` lines by 10:25, and `nvidia-smi -q` reported 4,764 PCIe replays since reset. A later recheck at 10:31 had 5,081 `AER:` lines and 9,687 replays. Link was gen 3 x16. The card stayed on the riser. Display stayed enabled. Correctable AER and replays are still accumulating with no GPUtronic job running.

## Card and driver after the reboot

`nvidia-smi` and `/proc/driver/nvidia/version` both report 595.112.13. `scripts/gpu_guard.sh driver-check` from `origin/main` printed `[GUARD] driver kernel=595.112.13 userspace=595.112.13`. `scripts/gpu_guard.sh temp` printed 46. The driver was not changed.

`pgrep -a nvidia-cuda-mps` printed nothing. `/tmp` has no `gputronic` directory. Last night's MPS pipe directory was `/tmp/gputronic-batched-mps`, and the reboot cleared `/tmp`. The MPS log directory on the 1 TB drive is empty. Last night's `mps-status.txt` says `MPS_START_FAILED`, after the GPU had already dropped off.

## Where the run got to

Newest log folder: `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults/`, last written 04:43.

The campaign had finished Pass 50 measurement step 1, the light Gold diagnostic in step 5, and the first two of the six no-MPS holds in step 2. It was in the third hold, `hold-default-b`, when the GPU locked. MPS holds and load steps had not started.

Last `nvidia-smi dmon` samples, 1 Hz, from `dmon.log`:

| Time | Power | Temp | SM | Clock |
| --- | ---: | ---: | ---: | ---: |
| about 04:35, start of hold-default-b | 167 W | 59 C | 100% | 2880 MHz |
| about 04:40, last live hold sample | 186 W | 63 C | 100% | 2842 MHz |
| 04:42 and after, logger stuck | 186 W | 63 C | 100% | 2835 MHz |

The logger kept writing the same 186 W, 63 C, 2835 MHz line after the GPU stopped answering. Those later lines are not live samples. Temperature stayed well under 83 C.

Last 40 lines of `hold-default-b-gold.txt`:

```
[TEL] t= 268s | Z_raw=1.498 Z_hat=1.498 dZ=0.053 | Zc=1.498 Zt=0.000 sel=cuda | rate=30974866 rate_t=0 | n= 55 | hz~34396 | pulses=8427700208
[TEL] t= 269s | Z_raw=1.425 Z_hat=1.425 dZ=-0.048 | Zc=1.425 Zt=0.000 sel=cuda | rate=32567216 rate_t=0 | n= 55 | hz~37943 | pulses=8459133184
[TEL] t= 270s | Z_raw=1.489 Z_hat=1.489 dZ=0.069 | Zc=1.489 Zt=0.000 sel=cuda | rate=31167854 rate_t=0 | n= 56 | hz~42987 | pulses=8490486576
[TEL] t= 271s | Z_raw=1.415 Z_hat=1.415 dZ=-0.020 | Zc=1.415 Zt=0.000 sel=cuda | rate=32781564 rate_t=0 | n= 54 | hz~26837 | pulses=8522009840
[TEL] t= 272s | Z_raw=1.438 Z_hat=1.438 dZ=0.085 | Zc=1.438 Zt=0.000 sel=cuda | rate=32264872 rate_t=0 | n= 56 | hz~48192 | pulses=8553446608
[TEL] t= 273s | Z_raw=1.534 Z_hat=1.498 dZ=0.083 | Zc=1.534 Zt=0.000 sel=cuda | rate=30243638 rate_t=0 | n= 54 | hz~38613 | pulses=8584830064
[TEL] t= 274s | Z_raw=1.455 Z_hat=1.455 dZ=0.060 | Zc=1.455 Zt=0.000 sel=cuda | rate=31882172 rate_t=0 | n= 56 | hz~35572 | pulses=8616144112
[TEL] t= 275s | Z_raw=1.474 Z_hat=1.473 dZ=0.078 | Zc=1.474 Zt=0.000 sel=cuda | rate=31481616 rate_t=0 | n= 54 | hz~29821 | pulses=8647600032
[TEL] t= 276s | Z_raw=1.426 Z_hat=1.426 dZ=-0.056 | Zc=1.426 Zt=0.000 sel=cuda | rate=32540648 rate_t=0 | n= 57 | hz~39305 | pulses=8678877472
[TEL] t= 277s | Z_raw=1.492 Z_hat=1.492 dZ=0.048 | Zc=1.492 Zt=0.000 sel=cuda | rate=31091832 rate_t=0 | n= 54 | hz~27831 | pulses=8710346400
[TEL] t= 278s | Z_raw=1.412 Z_hat=1.412 dZ=0.006 | Zc=1.412 Zt=0.000 sel=cuda | rate=32862804 rate_t=0 | n= 55 | hz~40280 | pulses=8741693088
[TEL] t= 279s | Z_raw=1.604 Z_hat=1.604 dZ=0.169 | Zc=1.604 Zt=0.000 sel=cuda | rate=28932424 rate_t=0 | n= 55 | hz~42558 | pulses=8773110576
[TEL] t= 280s | Z_raw=1.448 Z_hat=1.448 dZ=-0.048 | Zc=1.448 Zt=0.000 sel=cuda | rate=32050856 rate_t=0 | n= 55 | hz~17587 | pulses=8804571744
[TEL] t= 281s | Z_raw=1.428 Z_hat=1.428 dZ=-0.044 | Zc=1.428 Zt=0.000 sel=cuda | rate=32494956 rate_t=0 | n= 55 | hz~39632 | pulses=8836050384
[TEL] t= 282s | Z_raw=1.431 Z_hat=1.431 dZ=-0.059 | Zc=1.431 Zt=0.000 sel=cuda | rate=32432144 rate_t=0 | n= 55 | hz~37567 | pulses=8867475280
[TEL] t= 283s | Z_raw=1.569 Z_hat=1.569 dZ=0.153 | Zc=1.569 Zt=0.000 sel=cuda | rate=29577714 rate_t=0 | n= 56 | hz~39565 | pulses=8898838352
[TEL] t= 284s | Z_raw=1.434 Z_hat=1.434 dZ=-0.028 | Zc=1.434 Zt=0.000 sel=cuda | rate=32351204 rate_t=0 | n= 55 | hz~40837 | pulses=8930345520
[SILENCE] state=1 gap_s=0.002 tail_s=0.007 n=53 integral=0.0008
[SILENCE] state=0 gap_s=0.004 tail_s=0.007 n=53 integral=0.0008
[TEL] t= 285s | Z_raw=1.516 Z_hat=1.516 dZ=0.105 | Zc=1.516 Zt=0.000 sel=cuda | rate=30615508 rate_t=0 | n= 56 | hz~22924 | pulses=8961582336
[TEL] t= 286s | Z_raw=1.462 Z_hat=1.462 dZ=0.027 | Zc=1.462 Zt=0.000 sel=cuda | rate=31731548 rate_t=0 | n= 55 | hz~44566 | pulses=8992979856
[TEL] t= 287s | Z_raw=1.612 Z_hat=1.613 dZ=0.178 | Zc=1.612 Zt=0.000 sel=cuda | rate=28775200 rate_t=0 | n= 55 | hz~30410 | pulses=9024293008
[TEL] t= 288s | Z_raw=1.429 Z_hat=1.429 dZ=0.012 | Zc=1.429 Zt=0.000 sel=cuda | rate=32466160 rate_t=0 | n= 55 | hz~25809 | pulses=9055654816
[TEL] t= 289s | Z_raw=1.509 Z_hat=1.509 dZ=0.154 | Zc=1.509 Zt=0.000 sel=cuda | rate=30739330 rate_t=0 | n= 55 | hz~26685 | pulses=9086998608
[TEL] t= 290s | Z_raw=1.434 Z_hat=1.434 dZ=-0.004 | Zc=1.434 Zt=0.000 sel=cuda | rate=32350486 rate_t=0 | n= 55 | hz~15844 | pulses=9118534800
[TEL] t= 291s | Z_raw=1.572 Z_hat=1.572 dZ=0.146 | Zc=1.572 Zt=0.000 sel=cuda | rate=29512640 rate_t=0 | n= 55 | hz~24338 | pulses=9149828320
[TEL] t= 292s | Z_raw=1.439 Z_hat=1.439 dZ=-0.541 | Zc=1.439 Zt=0.000 sel=cuda | rate=32251948 rate_t=0 | n= 55 | hz~52320 | pulses=9181344560
[TEL] t= 293s | Z_raw=1.456 Z_hat=1.456 dZ=-0.190 | Zc=1.456 Zt=0.000 sel=cuda | rate=31875996 rate_t=0 | n= 57 | hz~46004 | pulses=9212683296
[TEL] t= 294s | Z_raw=1.439 Z_hat=1.437 dZ=-0.047 | Zc=1.439 Zt=0.000 sel=cuda | rate=32238664 rate_t=0 | n= 54 | hz~27429 | pulses=9244207744
[TEL] t= 295s | Z_raw=1.433 Z_hat=1.433 dZ=-0.007 | Zc=1.433 Zt=0.000 sel=cuda | rate=32373522 rate_t=0 | n= 56 | hz~45011 | pulses=9275605920
[TEL] t= 296s | Z_raw=1.459 Z_hat=1.458 dZ=0.053 | Zc=1.459 Zt=0.000 sel=cuda | rate=31798574 rate_t=0 | n= 55 | hz~46280 | pulses=9307003760
[TEL] t= 297s | Z_raw=1.455 Z_hat=1.455 dZ=1.072 | Zc=1.455 Zt=0.000 sel=cuda | rate=31896732 rate_t=0 | n= 57 | hz~60538 | pulses=9338401664
[TEL] t= 298s | Z_raw=1.466 Z_hat=1.460 dZ=0.487 | Zc=1.466 Zt=0.000 sel=cuda | rate=31642824 rate_t=0 | n= 54 | hz~38884 | pulses=9369943504
[TEL] t= 299s | Z_raw=1.446 Z_hat=1.446 dZ=0.216 | Zc=1.446 Zt=0.000 sel=cuda | rate=32092038 rate_t=0 | n= 56 | hz~36009 | pulses=9401259232
[SILENCE] state=1 gap_s=0.002 tail_s=0.007 n=55 integral=-0.0008
[SILENCE] state=2 gap_s=0.040 tail_s=0.007 n=82 integral=0.0000
[SILENCE] state=0 gap_s=0.050 tail_s=0.050 n=82 integral=0.0000
[SILENCE] state=1 gap_s=0.002 tail_s=0.050 n=81 integral=-0.0011
[SILENCE] state=2 gap_s=0.053 tail_s=0.050 n=82 integral=0.0000
[TEL] t= 300s | Z_raw=1.835 Z_hat=1.835 dZ=0.000 | Zc=1.835 Zt=0.000 sel=cuda | rate=25283604 rate_t=0 | n= 82 | hz~17807 | pulses=9425465888
```

## Code

The Pass 50 worktree was `/tmp/gputronic-batched-defaults`. The reboot cleared `/tmp`. The source edits are gone. The campaign scripts, `score.py`, and the run logs survived on the 1 TB drive.

Git checks this morning:

- `git fsck --no-dangling` exited 0.
- Lab checkout `/media/dad/1TB HDD/GPUtronic` is local `main` at `4fe0421`, clean, 24 commits behind `origin/main`.
- `git stash list` is empty.
- Local branch `test-results/2026-12-30_batched-defaults` exists and still points at `fa58944`. It has no Pass 50 commit. Its reflog is only `branch: Created from origin/main`.
- `origin/main` is `fa58944`.
- `origin/controller-fixes` is `c537445`, the recovery note. The recovery text asked to confirm `0a4bea0`; that was the tip before the recovery note was published.
- No results branch for Pass 50 is on GitHub.

The worktree for the resume is now `/media/dad/1TB HDD/gputronic-work/batched-defaults`, on that local branch, at `fa58944`. Dead `/tmp` worktree records were pruned so that branch could be checked out.

`origin/main` still has `GPUTRONIC_PULSE_LOCAL` and `GPUTRONIC_CTRL_CACHE` as test switches, off by default. Last night's Gold logs print `[PULSE] pulse_local=1` and `[CTRL] ctrl_cache=1 cache_us=1000` with those env vars unset, and print `0` when the campaign set both to `0`. That is log evidence that a default-on build ran. The source of that build is not in git.

Transfer and Episode logs from last night do not print `pulse_local` or `ctrl_cache`. Their free-run rates, about 253,000 pulses/s on Transfer and about 654,000 on Episode, match the old Transfer and Episode plants. Those two checks do not show that the Gold pulse batch was applied to them.

## What last night already measured

These are hardware results from the lost build, read back from the surviving logs. They are not a finished Pass 50. The code that produced them is gone, so they cannot be treated as the result of a committed default.

Light checks, new defaults, gain env vars unset:

| Check | Gate | CHECK | continuous | in band | dyno R² | admit | free-run |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold | PASS | 1.450 | 1.492 | 63.9% | 0.9999 | 1 | 315,714,178 |
| Transfer | PASS | 1.446 | 1.458 | 42.7% | 0.9930 | 1 | 252,956 |
| Episode | PASS | 1.424 | 1.486 | 55.8% | 0.8770 | 1 | 654,015 |
| Gold, both switches 0 | PASS | 1.551 | 1.455 | 38.4% | 0.9955 | 1 | 528,807 |
| Transfer, both switches 0 | PASS | 1.450 | 1.456 | 37.5% | 0.9959 | 1 | 252,606 |
| Episode, both switches 0 | PASS | 1.572 | 1.478 | 54.0% | 0.8764 | 1 | 660,002 |
| Gold, idle-exit | PASS | 1.412 | 1.489 | 63.6% | 0.9996 | 1 | 309,090,042 |

On the light Gold body, turning the pulse batch on raised free-run from 528,807 pulses/s to 315,714,178 pulses/s. The idle-exit Gold check, which failed in Pass 49, passed on that build, with `admit=1`. The light idle-exit dyno moved the rate with the live count: 264,487,264 pulses/s at 82 SMs, 16,276,828 at 4 SMs, R² 0.9992.

Two no-MPS 300 s holds finished, scored from 8 s:

| Hold | rate_ref | mean Z | in band | count | SM moves | silence holds / releases |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| default-a | 45,678,180 | 1.4962 | 69.5% | 55.70, 53 to 63 | 8,034 | 70 / 0 |
| idle-exit-a | 46,804,304 | 1.4832 | 74.6% | 54.83, 53 to 61 | 7,900 | 5 / 0 |

Those two holds are one pair, on two plant rates. They are not the six-hold comparison. Idle-exit-a printed 4,008 spawns, median 25 µs, max 418 µs, and no `[SPAWN] stuck`.

## Stop

Step 0 found `Xid` 39, 109, 119, and 154, plus `NVRM` reset-required faults, on the GPU that drives this display. The recovery order says to stop after Step 0 and report before running anything else. That is the stop.

MPS did not cause the lock. The lock happened on a no-MPS default-idle hold. If the pass is resumed later, the MPS holds still need a separate decision, because a second lock with the display GPU wedged is the failure we just had. The first resume step, if one is allowed, should be a short Gold check on a rebuilt and pushed default, with the temperature logger on the 1 TB drive, and not another unattended 300 s campaign.

The remaining Pass 50 work is: restore the compiled pulse and cache defaults in git, push that commit, rerun the light checks on the committed build, finish the matched holds, decide the MPS holds, run the load steps, and write the Pass 50 verdicts. `main` stays at `fa58944`. Nothing was merged.

## Recheck, 10:31

A second look this morning found the same stop. The current boot started at 10:14. It has no `Xid` line. `nvidia-smi` and `/proc/driver/nvidia/version` still report 595.112.13. Die temperature was 45 °C. MPS was not running. `/tmp` still has no `gputronic` directory. `git fsck --no-dangling` exited 0. The stash is empty. `origin/controller-fixes` is still `c537445`.

The surviving last-night logs were scored again. The seven light checks and the two finished holds match the tables above. `hold-default-b` still ends at the 300 s telemetry line with `n=82` after two silence releases.

This report is the recovery finding on `test-results/2026-12-30_batched-defaults`. No GPU run was started after the reboot. Pass 50 stays stopped until the `Xid` finding is reviewed. `main` stays at `fa58944`.

## Link baseline, 10:55 to 11:05

The link-check order is `docs/directives/fiftieth-pass-link-check-2026-12-30.md` (`ed6df71`). It asks Ben to reseat the riser, then asks for a 10-minute idle baseline of replay count and `AER:` lines. The gate is a nearly flat link. Thousands of new errors in that window stop the pass.

No reseat reboot had happened. The machine was still on the 10:14 boot. Only the desktop was on the card. MPS was not running. This boot still had no `Xid`. The raw samples are `/media/dad/1TB HDD/GPUtronic-logs/2026-12-30_batched-defaults/link-baseline-before-reseat.txt`.

| Time | Link | Replays since reset | Replay rollovers | `AER:` lines | Temp |
| --- | --- | ---: | ---: | ---: | ---: |
| 10:55:18 | gen 3 x16 | 13,222 | 49 | 7,587 | 43 °C |
| 11:05:23 | gen 2 x16 | 16,839 | 57 | 11,141 | 46 °C |
| 11:05:36 | gen 3 x16 | 16,967 | 57 | 11,216 | 46 °C |

Over those 10 minutes the replay count rose by 3,617 and the `AER:` line count rose by 3,554. That is the same climb the gate names: thousands, with no GPUtronic job running. At the 10-minute sample the link read gen 2. Thirteen seconds later it read gen 3 again. The downshift was brief. The error climb was not.

The gate failed. No GPU run was started. The compiled defaults were not rebuilt. Pass 50 stays stopped until the riser is reseated and a later idle baseline is nearly flat. `main` stays at `fa58944`.
