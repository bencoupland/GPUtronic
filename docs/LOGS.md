# Run logs

Run logs are not tracked at the tip of this repository. A checked copy lives at:

`/media/dad/1TB HDD/GPUtronic-logs/`

The inner names match the old `logs/` tree (`2026-10-18_fifteenth-pass/`, `2026-10-12_5080/`, and the rest). On 2026-11-29 that copy had 2167 files and 2959455078 bytes, the same count and size as the work tree before `logs/` left the index.

History was not rewritten. A fresh clone still downloads the old log blobs. Do not add `logs/` back to git. A later pass that wants a new log puts it in that directory, or names a different path here if this one is not writable.

During a campaign run the output is written to tmpfs first, under `/dev/shm`, by `scripts/memory_logs.sh`. The working directory and the build stay on disk. After the run the files are copied to the store above, each file is checked by size and `sha256sum`, and only then are the tmpfs files cleared. A failed copy leaves the tmpfs files in place. The wrapper refuses to start if the archive destination for that run name already exists, and it never deletes an existing archive. If the wrapper is interrupted, it restores the worktree's `results/` directory and copies the remaining output to a `NAME-interrupted` archive marked `UNVERIFIED`, keeping the tmpfs files as well.

The Pass 54 campaign copy is `/media/dad/1TB HDD/GPUtronic-logs/2027-01-01_memory-logs-slide/`. The measurement is `docs/analysis/memory-logs-slide-2027-01-01.md`.
