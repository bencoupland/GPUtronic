#!/usr/bin/env python3
"""Host self-test for scripts/memory_logs.sh. Does not use the GPU."""
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "memory_logs.sh"


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="memory-logs-") as tmp:
        work = Path(tmp) / "work"
        archive = Path(tmp) / "archive"
        (work / "results").mkdir(parents=True)
        (work / "results" / "tracked.txt").write_text("keep\n")
        shm = Path(tmp) / "shm"
        env = os.environ.copy()
        env["MEMORY_LOG_SHM"] = str(shm)
        env["MEMORY_LOG_MARGIN_KB"] = "1"
        proc = subprocess.run(
            [
                "bash", str(SCRIPT), "--no-monitor", "probe", "20",
                str(work), str(archive), "--",
                "bash", "-c", "printf 'csv\\n' > results/probe.csv && pwd > results/cwd.txt",
            ],
            env=env,
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            print("memory-logs self-test FAIL run")
            return 1
        copied = archive / "probe" / "results" / "probe.csv"
        if copied.read_text() != "csv\n":
            print("memory-logs self-test FAIL copy")
            return 1
        cwd = (archive / "probe" / "results" / "cwd.txt").read_text().strip()
        if Path(cwd).resolve() != work.resolve():
            print("memory-logs self-test FAIL cwd", cwd)
            return 1
        if (work / "results" / "tracked.txt").read_text() != "keep\n":
            print("memory-logs self-test FAIL tracked file")
            return 1
        if (work / "results").is_symlink() or (work / "results.memlog-saved").exists():
            print("memory-logs self-test FAIL restore")
            return 1
        if (shm / "probe").exists():
            print("memory-logs self-test FAIL tmpfs not cleared")
            return 1
        report = (archive / "probe-sha256.txt").read_text()
        if "VERIFY_PASS" not in report:
            print("memory-logs self-test FAIL checksum")
            return 1
    print("memory-logs self-test PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
