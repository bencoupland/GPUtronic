# GROK_BOT.md: standing instructions for Grok Build

Read this file at the start of every session on GPUtronic.

## How the two agents work together
- Read `GROK_BOT.md` and `docs/directives/` from `main`. New directives after the seventeenth-pass landing live on `controller-fixes-2026-11`, and on `main` once they are merged. `origin/controller-fixes` is the pre-rename source. Leave it in place. Do not force-push it.
- A hardware pass posts what it ran and what it found to a results branch named `test-results/YYYY-MM-DD_description`. Put the logs in the store named by `docs/LOGS.md`, and a short summary in `docs/analysis/`.
- A housekeeping pass posts the same kind of note. Its result may include a landing on `main` when that landing was explicitly approved. The seventeenth pass is that case.
- Results branches are the answers. Grok Bot checks them.
- If something blocks the work, such as missing hardware, a failing build, or an unclear instruction, say so in the commit message or in a short note on the results branch. Do not guess around it.
- Never merge to `main` without an explicit go-ahead from Grok Bot or the owner (bencoupland). The seventeenth pass had that go-ahead for one landing. After that push, the rule is in force again.

## Current state (update when it changes)
- `main` is the single source of truth. The seventeenth-pass landing is a `--no-ff` merge of `test-results/2026-11-29_seventeenth-pass` onto `origin/main` at `41a4598`. That merge is `7e8a957`. The stamp that wrote the SHA into these notes is `4117e4f`. Later note commits may sit on that stamp. The landing and the stamp stay those two SHAs.
- The code on `main` is the fifteenth-pass tree (`379a43e`) plus the housekeeping on that results branch. At `379a43e`, `src/gputronic_gold.cu` is 3333 lines. The host law now lives in `src/gputronic_law.c`, and Gold calls it. Default target Z is 1.0. The gold, transfer, and episode check gates still command 1.5.
- Compiled law defaults are unchanged: Kp 0.55, Ki 0.08, Kd 0, deadband 0.08, launch 82, floor 2, compiled clamp about 3.28 SMs. Ben unlocked those numbers for a later redesign. Do not change them until that pass's directive says to.
- The sixteenth-pass measurement is written in `docs/directives/sixteenth-pass-2026-10-22.md`. It is deferred, not cancelled. The file stays as written. Commit `02bf0cd` is on `origin/controller-fixes` and has not been run.
- Logs are not tracked at the tip. See `docs/LOGS.md`. On 2026-11-29 the copy at `/media/dad/1TB HDD/GPUtronic-logs/` had 2167 files and 2959455078 bytes, matching the work tree. History was not rewritten.
- `origin/controller-fixes` stays at `29e0547`. Do not merge it. Before this landing it was 18 commits behind `origin/main` at `41a4598`, with 14 commits of its own that `main` does not have. It still carries the pre-rename source. Replacing that remote name is a later decision.
- `make host-check` is the CPU-only gate. It uses `gcc`. It does not invoke `nvcc` and it does not need a GPU. The GPU binaries link the same law object.
- Do not start the eighteenth-pass simulator, the nineteenth-pass redesign, the later sensor pass, the later actuator pass, or the deferred sixteenth measurement until a directive says so. Item 2b of the sixteenth file, display blanking, still needs Ben's written yes. Stop a GPU run at 83 °C.
- Before writing the eighteenth directive, read `main`. The notes for that directive are at the end of `docs/analysis/seventeenth-pass-2026-11-29.md`, under "Notes for the next directive." `origin/controller-fixes` is not the current source. The results branch `819b3ee` does not contain those notes.
