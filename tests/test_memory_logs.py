#!/usr/bin/env python3
"""Host self-test for scripts/memory_logs.sh. Does not use the GPU."""
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
import sys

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
        summary = (archive / "campaign-summary.tsv").read_text()
        if "probe" not in summary or "command" not in summary.splitlines()[0]:
            print("memory-logs self-test FAIL summary")
            return 1
    print("memory-logs self-test PASS")
    return 0


def extra_checks():
    with tempfile.TemporaryDirectory(prefix="memory-logs-extra-") as tmp:
        base = Path(tmp)
        work = base / "work"
        archive = base / "archive"
        shm = base / "shm"
        (work / "results").mkdir(parents=True)
        (work / "results" / "tracked.txt").write_text("keep\n")
        existing = archive / "taken"
        existing.mkdir(parents=True)
        (existing / "old.csv").write_text("old\n")
        (archive / "taken-space-before.txt").write_text("old space\n")
        env = dict(os.environ)
        env["MEMORY_LOG_SHM"] = str(shm)
        env["MEMORY_LOG_MARGIN_KB"] = "1"

        def snapshot():
            return {
                str(f.relative_to(base)): (
                    os.readlink(f) if f.is_symlink()
                    else f.read_bytes() if f.is_file()
                    else None
                )
                for f in sorted(base.rglob("*"))
            }

        def command(name, script):
            return [
                "bash", str(SCRIPT), "--no-monitor", name, "20",
                str(work), str(archive), "--", "bash", "-c", script,
            ]

        before = snapshot()
        refused = subprocess.run(
            command("taken", "touch started"),
            env=env, text=True, capture_output=True, timeout=10,
        )
        assert refused.returncode != 0, refused
        assert "already exists" in refused.stderr, refused.stderr
        assert snapshot() == before, "refusal changed existing files"

        normal = subprocess.run(
            command("normal", "echo wrapper-output; printf 'csv\\n' > results/probe.csv"),
            env=env, text=True, capture_output=True, timeout=10,
        )
        assert normal.returncode == 0, normal.stderr
        log = archive / "normal" / "monitor" / "normal-memory-logs.txt"

        for name, sig in (("int", signal.SIGINT), ("term", signal.SIGTERM)):
            proc = subprocess.Popen(
                command(name, "printf 'partial\\n' > results/probe.csv; exec sleep 20"),
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                ready = shm / name / "results" / "probe.csv"
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and proc.poll() is None:
                    if ready.is_file() and ready.read_text() == "partial\n":
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError("interrupt test run did not start")
                proc.send_signal(sig)
                out, err = proc.communicate(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
            partial = archive / (name + "-interrupted")
            assert proc.returncode == 128 + int(sig), (proc.returncode, out, err)
            assert not (work / "results").is_symlink()
            assert (work / "results" / "tracked.txt").read_text() == "keep\n"
            assert not (work / "results.memlog-saved").exists()
            assert (partial / "results" / "probe.csv").read_text() == "partial\n"
            assert (partial / "UNVERIFIED.txt").is_file()
            assert ready.read_text() == "partial\n"
            assert not (archive / name).exists()
    return 0


if __name__ == "__main__":
    try:
        result = extra_checks()
    except Exception as exc:
        print(f"memory-logs self-test FAIL refusal or interruption: {exc!r}")
        sys.exit(1)
    sys.exit(result or main())
