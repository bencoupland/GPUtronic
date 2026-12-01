# GROK_BOT.md: standing instructions for Grok Build

Read `ROADMAP.md` first, then this file, at the start of every session on GPUtronic.

## How the two agents work together
- Read `ROADMAP.md`, then `GROK_BOT.md` and `docs/directives/`. New directives live on `controller-fixes`, and on `main` once they are merged. Do not force-push `controller-fixes`.
- A hardware pass posts what it ran and what it found to a results branch named `test-results/YYYY-MM-DD_description`. Put the logs in the store named by `docs/LOGS.md`, and a short summary in `docs/analysis/`.
- A housekeeping pass posts the same kind of note. Its result may include a landing on `main` when that landing was explicitly approved. The seventeenth pass was that case for the results chain. The eighteenth pass has a separate, docs-only go-ahead, described in its directive.
- Results branches are the answers. Grok Bot checks them and updates `ROADMAP.md` after each review.
- If something blocks the work, such as missing hardware, a failing build, or an unclear instruction, say so in the commit message or in a short note on the results branch. Do not guess around it.
- Never merge to `main` without an explicit go-ahead from Grok Bot or the owner (bencoupland). The seventeenth pass had that go-ahead for one landing. The eighteenth pass has a go-ahead only for a docs-only landing of `ROADMAP.md`, `GROK_BOT.md`, and `docs/directives/`. The simulator itself does not merge to `main`. After those approved pushes, the rule is in force again.

## Current state (update when it changes)
- `main` is the single source of truth for the code. The seventeenth-pass landing is a `--no-ff` merge of `test-results/2026-11-29_seventeenth-pass` onto `origin/main` at `41a4598`. That merge is `7e8a957`. The stamp that wrote the SHA into the seventeenth-pass notes is `4117e4f`. Later note commits may sit on that stamp. The landing and the stamp stay those two SHAs. At the start of the eighteenth pass, `main` may still be at `103cd7c` until the docs-only landing in that directive's item 0.
- The code on `main` is the fifteenth-pass tree (`379a43e`) plus the seventeenth-pass housekeeping. At `379a43e`, `src/gputronic_gold.cu` is 3333 lines. The host law now lives in `src/gputronic_law.c`, and Gold calls it. Default target Z is 1.0. The gold, transfer, and episode check gates still command 1.5.
- Compiled law defaults are unchanged: Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs. Ben unlocked those numbers for a later redesign. Do not change them until that pass's directive says to.
- The sixteenth-pass measurement is written in `docs/directives/sixteenth-pass-2026-10-22.md`. It is deferred, not cancelled. The file stays as written. It has not been run.
- Logs are not tracked at the tip. See `docs/LOGS.md`. On 2026-11-29 the copy at `/media/dad/1TB HDD/GPUtronic-logs/` had 2167 files and 2959455078 bytes, matching the work tree. History was not rewritten.
- Directives live on `controller-fixes`, on the current tree (a fast-forward of `main` at `103cd7c` plus documentation). The temporary name `controller-fixes-2026-11` was retired on 2026-11-29. Do not force-push `controller-fixes`. Do not merge the old pre-rename tip (`29e0547`); that history is no longer the branch tip.
- `make host-check` is the CPU-only gate. It uses `gcc`. It does not invoke `nvcc` and it does not need a GPU. The GPU binaries link the same law object.
- The current pass is the twentieth: the controller redesign on the pulse sensor, in the simulator and then on the 5080, behind an off-by-default law selector (`docs/directives/twentieth-pass-2026-12-01.md`). The eighteenth (simulator) and nineteenth (PM Sampling, Not usable) passes are done. PM Sampling is an offline validation tool only. Do not start the actuator-yield pass or the deferred sixteenth measurement until a directive says so. Item 2b of the sixteenth file, display blanking, still needs Ben's written yes. Stop a GPU run at 83 °C.
