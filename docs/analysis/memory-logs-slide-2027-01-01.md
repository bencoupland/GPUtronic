# Memory logs and the in-band slide, 2027-01-01

Fifty-fourth pass. Branch `test-results/2027-01-01_memory-logs-slide`, started from `main` at `6eee2e8`. Code `7de71b3` adds `scripts/memory_logs.sh`. Code `0828154` keeps the wrapper's own stdout and stderr on tmpfs during the run. Gold, Transfer, and Episode sources are unchanged from `6eee2e8`. The compiled law is unchanged. Idle-exit stayed off. The beat tracer stayed off. Logs are `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_memory-logs-slide/`.

Every number below was measured on the RTX 5080. Nothing in this note is modelled. Where a sentence is an inference from those measurements, it says so.

## Setup

Measured on the RTX 5080, driver 595.112.13 matching kernel and userspace, CUDA 12.8, `sm_120`. The card stayed on the riser. MPS stayed off. The control thread stayed unpinned. Gain, slew, and unwind env vars were unset. Light checks used the default light plant, with the peak env vars unset. Holds used the full-pipe plant: `GPUTRONIC_PEAK_ACC=32`, `GPUTRONIC_PEAK_ROUNDS=512`, `GPUTRONIC_THREADS=512`, `GPUTRONIC_WORK_LOAD=1`, target Z 1.5. Command: `./build/gputronic_gold run 300 1.5`.

The machine was on the 2026-12-30 17:01:31 boot. At 16:14:10 the die was 44 °C, `display_active` read Enabled, and the idle link read gen 3 x16. MemAvailable was 93,686,292 kB. `/dev/shm` had 49,417,064 KB free. The CPU governor was `schedutil`, and cpu0 read 1,197,154 kHz. This boot had no GPU `Xid`, no `CmpltTO`, no uncorrectable AER, and no heartbeat loss. Correctable replay and `AER:` counts were already high. Those counts are logged only.

`make host-check` printed `host-check PASS`, `beat-trace self-test PASS`, and `memory-logs self-test PASS` before the first GPU run. Both trees were built with `/usr/local/cuda-12.8/bin/nvcc -arch=sm_120 -O3 -Iinclude -Xcompiler "-Wall -Wextra" -lineinfo --use_fast_math`. Gold printed `pulse_local=1`, `ctrl_cache=1`, `Kp=1.000`, `Ki=1.5000`, `cpu=unpinned`, and `i_unwind=3.0000`.

Link rules followed the Pass 50 gen 3 resume. A stop would have been a GPU `Xid`, a GSP heartbeat loss, `ERR!` in `nvidia-smi`, a fatal or uncorrectable AER, a `CmpltTO`, a hang, an unreadable temperature, or 83 °C. A stall over 20 ms would also have ended the campaign. None of those fired. This seat issued no display-blanking command, and made no driver, BIOS, link, or kernel-parameter change.

## Memory logging

`scripts/memory_logs.sh` is the campaign wrapper. The working directory and the build stay on the 1 TB drive. For one run the script moves the worktree `results/` aside, points `results/` at a fresh directory under `/dev/shm/gputronic-memory-logs/<name>/results`, and sends monitor output and the wrapper's own stdout and stderr to the same tmpfs tree. The binaries keep writing the relative path `results/`.

Before each run the script records MemAvailable and free space on `/dev/shm`. The stated margin is 4 GiB for each. One full-pipe hold writes about 700 MB. 4 GiB covers that hold, the monitor logs, and a second run's worth of room. A run does not start below that margin. After the run the script copies every output file to that run's directory on the 1 TB drive, checks the size and `sha256sum` of each file, puts the on-disk `results/` directory back, and only then clears the tmpfs files. If the copy or the check fails, the tmpfs files stay and the script exits 3. Tracked files that live under `results/` are moved aside for the run and put back afterward.

The same wrapper ran the current tree and the Pass 51 tree. The Pass 52 monitor, `scripts/campaign_monitor.sh`, stayed the in-run watch: a 1 Hz temperature guard, a 10 s link sample, and the journal scan and full `nvidia-smi` dump only before and after the run.

On every archived run, MemAvailable stayed between 93,839,724 kB and 94,393,224 kB, and `/dev/shm` free space stayed 49,417,064 KB. Every archive ends `VERIFY_PASS`. A later rehash of every archived file matched the recorded size and sha256. After the campaign, `/dev/shm/gputronic-memory-logs` was empty, and both worktree `results/` directories were ordinary directories again.

## File-descriptor proof

The first sample, `fd-proof`, finished and verified, and the Gold check passed: CHECK 1.490, continuous 1.492, in-band 78.1%, free-run 276,141,502.9 pulses/s. That sample is discarded as the file-descriptor proof. The sampler matched the wrapper command line, so it recorded the shell pid. The recorded cwd was the Pass 51 worktree, and the wrapper stdout was still on the 1 TB drive. `0828154` then kept the wrapper's own output on tmpfs.

The proof used for this pass is `fd-proof-2`, matched on `/proc/*/exe` ending in `gputronic_gold`. Gold pid 371217. The cwd was `/media/dad/1TB HDD/gputronic-work/memory-logs-slide`. `results` was a symlink to `/dev/shm/gputronic-memory-logs/fd-proof-2/results`. Open file descriptors:

- fd 1 and fd 2: `/dev/shm/gputronic-memory-logs/fd-proof-2/monitor/fd-proof-2.wrapper.txt`
- fd 37: `/dev/shm/gputronic-memory-logs/fd-proof-2/results/gputronic_gold_dyno.csv`
- fd 38: `/dev/shm/gputronic-memory-logs/fd-proof-2/results/gputronic_gold_dyno_summary.csv`

The sample was taken during the dyno, so the open CSVs were the dyno files. The closed-loop CSV was written afterward through the same `results/` symlink and arrived in the archive. The check passed: CHECK 1.453, continuous 1.483, in-band 65.5%, free-run 313,459,146.9 pulses/s, dyno R² 1.0000. Closed-loop longest gap 0.487 ms. Dyno longest gap 1.631 ms. No stall. After that check the idle link read gen 2. That reading is logged only. `display_active` stayed Enabled.

## Comparison order

Two builds, same boot, same wrapper, same monitor:

- Current: `main` at `6eee2e8`, worktree `/media/dad/1TB HDD/gputronic-work/memory-logs-slide`.
- Pass 51: `main` at `554066f`, worktree `/media/dad/1TB HDD/gputronic-work/pass51-main`.

From `554066f` to `6eee2e8`, Gold source changed only in the clock stamps, the stall timestamps, the CPU-pin parsing, and the off-by-default beat tid print. The law, Transfer, and Episode sources match. The Pass 52 build `623b47c` was left out. The first pair did not split the two builds, and the later recovery appeared on both.

The order was balanced: current, Pass 51, Pass 51, current. Each block ran Gold, Transfer, and Episode light checks, then one 300 s default full-pipe hold, with 5 s between runs. Light-check limit 180 s. Hold limit 380 s. The campaign ran from 16:21:21 to 17:39:46 and ended `CAMPAIGN_DONE`. Every run ended rc=0, admitted, and stopped cleanly. Every run had `stalls20=0` and no `[STALL]` line.

In-band share is the share of closed-loop CSV ticks inside 0.08 of 1.5, from t >= 4 s on Gold and from t >= 3 s on Transfer and Episode. Holds are scored from 8 s to 300 s. Transfer and Episode closed-loop count ranges include 2 and 82, from the start and the end of those checks. Those ranges are not hold counts.

## Light checks

All twelve light-check gates passed.

| Run | Build | CHECK | Continuous | In band | Below 1.42 | Above 1.58 | Dyno R² | Free-run | Longest gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a1 Gold | current | 1.434 | 1.485 | 66.7% | 16.3% | 16.9% | 0.9999 | 303,325,905.3 | 1.209 ms |
| a1 Transfer | current | 1.498 | 1.460 | 50.7% | 39.7% | 9.6% | 0.9934 | 251,141.0 | 1.867 ms |
| a1 Episode | current | 1.498 | 1.489 | 60.5% | 22.7% | 16.8% | 0.8731 | 653,678.0 | 0.186 ms |
| b1 Gold | Pass 51 | 1.530 | 1.482 | 67.5% | 16.4% | 16.0% | 0.9998 | 312,902,546.2 | 1.770 ms |
| b1 Transfer | Pass 51 | 1.493 | 1.457 | 47.4% | 42.8% | 9.8% | 0.9949 | 253,856.1 | 1.808 ms |
| b1 Episode | Pass 51 | 1.518 | 1.489 | 61.4% | 21.7% | 16.9% | 0.8716 | 646,036.4 | 0.702 ms |
| b2 Gold | Pass 51 | 1.460 | 1.486 | 67.8% | 15.6% | 16.5% | 1.0000 | 313,318,618.8 | 1.818 ms |
| b2 Transfer | Pass 51 | 1.465 | 1.467 | 86.9% | 11.2% | 1.9% | 0.9933 | 265,556.0 | 1.698 ms |
| b2 Episode | Pass 51 | 1.449 | 1.470 | 89.8% | 7.9% | 2.3% | 0.8698 | 694,608.7 | 0.201 ms |
| a2 Gold | current | 1.469 | 1.473 | 92.8% | 3.1% | 4.1% | 0.9995 | 334,707,486.7 | 3.008 ms |
| a2 Transfer | current | 1.450 | 1.459 | 85.1% | 13.2% | 1.7% | 0.9949 | 262,218.8 | 1.536 ms |
| a2 Episode | current | 1.458 | 1.477 | 89.4% | 8.3% | 2.3% | 0.8759 | 690,807.4 | 0.202 ms |

The longest gap on each light check is the longer of the dyno gap and the closed-loop gap. Every one stayed under 20 ms. The longest closed-loop gap on these checks was 3.008 ms, on a2 Gold.

On the first pair, current and Pass 51 both read low, and they read close to each other: Gold 66.7% and 67.5%, Transfer 50.7% and 47.4%, Episode 60.5% and 61.4%. Gold free-run sat near 303 to 313 million pulses/s.

On the second Pass 51 block, Transfer rose to 86.9% and Episode to 89.8%. Gold stayed at 67.8%, with free-run 313,318,618.8 pulses/s. That Gold result is mixed with the Transfer and Episode recovery on the same block.

On the last current block, Gold rose to 92.8%, Transfer to 85.1%, and Episode to 89.4%. Gold free-run was 334,707,486.7 pulses/s, close to the Pass 51 record of 331,885,381 pulses/s.

## Holds

All four holds stopped cleanly, printed `plant=0` and `integral_on_rail=0`, and stayed free of stalls over 20 ms.

| Hold | Build | `rate_ref` | Mean Z | In band | Below 1.42 | Above 1.58 | Count | Longest gap | CSV bytes | Peak °C | Journal `AER:` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| a1 | current | 46,348,188 | 1.4923 | 65.0% | 15.8% | 19.2% | 55.04 (53–60) | 1.434 ms | 608,923,120 | 62 | 2,002 |
| b1 | Pass 51 | 45,751,516 | 1.4924 | 64.1% | 16.4% | 19.4% | 54.43 (52–59) | 1.767 ms | 582,872,487 | 62 | 1,975 |
| b2 | Pass 51 | 49,226,136 | 1.4663 | 95.9% | 1.5% | 2.6% | 55.96 (54–59) | 1.618 ms | 526,728,047 | 63 | 1,793 |
| a2 | current | 49,467,820 | 1.4654 | 95.8% | 1.6% | 2.7% | 56.28 (54–61) | 1.543 ms | 519,577,782 | 63 | 1,804 |

The first pair landed on the 46 million plant. Both holds sat near mean Z 1.492, with about 65% of ticks in band, and with the out-of-band ticks split on both sides of the band. The second pair landed on the 49 million plant. Both holds sat near mean Z 1.466, with about 96% of ticks in band, and with few out-of-band ticks. Pass 51 Hold D, on the 49.4 million plant, was 95.9% in band and mean Z 1.4656.

The low-in-band holds sat closer to 1.5, with more scatter. The high-in-band holds sat farther under 1.5, with less scatter. Mean Z and in-band share moved in opposite directions on these four holds.

## Conditions

`display_active` stayed Enabled from the machine start through the after snapshot of b2 Gold, at 17:04:05. That snapshot still read Enabled, and the idle link read gen 2. The before snapshot of b2 Transfer, at 17:05:36, read Disabled, and the idle link read gen 1 x16. This seat issued no blanking command. The display stayed Disabled through a2 and the campaign end. After a2 Hold the die was 44 °C, the idle link read gen 1 x16, `display_active` read Disabled, and `Xid` stayed 0.

Busy in-run samples on the later holds still read gen 3 x16. The first 10 s sample of those holds still read the idle speed, then the busy samples read gen 3. After each later hold the idle link again read gen 1. Correctable counts did not stop a run. No checked journal contained `Xid`, `CmpltTO`, uncorrectable AER, or heartbeat loss.

The CPU governor stayed `schedutil`. cpu0 frequency samples before and after the runs sat near 1.197 to 1.200 GHz.

Beside the earlier records, on this same boot:

| Light check, in band | Pass 50 resume | Pass 51 | Pass 52 | Pass 53 | This pass, first pair | This pass, last block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold | 78.7% | 93.1% | 77.8% | 62.2% | 66.7% current, 67.5% Pass 51 | 92.8% current |
| Transfer | 78.2% | 91.8% | 80.0% | 42.4% | 50.7% current, 47.4% Pass 51 | 85.1% current |
| Episode | 72.3% | 91.2% | 56.4% | 59.4% | 60.5% current, 61.4% Pass 51 | 89.4% current |

Pass 51 light checks ran later that night, with the display Disabled and the idle link at gen 1. Gold free-run then was 331,885,381 pulses/s. Pass 52 light checks ran with the display Enabled and the idle link at gen 3. Gold free-run then was 272,929,251 pulses/s. Pass 53 light checks ran with the display Enabled. Gold free-run then was 317,541,356 pulses/s. Pass 50 resume compiled-default light checks are the first column above.

Display Disabled and idle gen 1 arrived with the recovery on b2 Transfer, b2 Episode, and the later holds. Pass 51's high light checks also ran with the display Disabled. b2 Gold stayed near 68% under that same display state. Display state, by itself, does not account for the slide.

## Answers

Every scored run logged to memory, and every copy to the 1 TB drive verified. The file-descriptor proof shows Gold's stdout, stderr, and dyno CSVs open on tmpfs. The closed-loop CSV used the same `results/` symlink and arrived in the archive.

Every run stayed free of stalls over 20 ms. The longest gap on the campaign was 3.008 ms. Logging the tick CSV to memory held the stall fix on this boot, on the light checks and on the four 300 s holds.

The in-band slide follows the conditions and the plant each run landed on. On the first pair the Pass 51 build also read low, and it read close to the current build. Both builds later recovered. The Gold sources differ only in clock stamps, stall timestamps, CPU-pin parsing, and the off-by-default beat tid print. The law, Transfer, and Episode sources match. The result is mixed on one block: b2 Gold stayed near 68% while b2 Transfer, b2 Episode, and the b2 hold recovered.

On the low Gold and hold runs, the out-of-band ticks sit on both sides of the band. On the low Transfer runs they sit mostly below 1.42. On the high holds they are few and split. The low mean Z on the high holds is about 1.466, still under 1.5, while the in-band share is about 96%.

Gold free-run on the recovered a2 check was close to the Pass 51 record. The low Gold checks sat near 303 to 313 million pulses/s.

The next look is a repeat of the light checks after the display and the idle link have settled, with Gold scored separately from Transfer and Episode. The law stays as it is.

`main` stays `6eee2e8`. This branch is not merged.
