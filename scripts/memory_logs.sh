#!/usr/bin/env bash
# Run one GPU command with every run output on tmpfs, then copy that output
# to the record-keeping drive and verify the copy.
#
# The working directory and the build stay in WORKTREE. For the run,
# WORKTREE/results is pointed at a fresh directory under /dev/shm, so the
# binaries keep writing the relative path results/ and the bytes land in
# memory. Monitor output goes to the same tmpfs directory. The tracked
# files that were in results/ are moved aside and put back after the run.
#
# Usage:
#   scripts/memory_logs.sh NAME LIMIT_S WORKTREE ARCHIVE_DIR -- command...
#   scripts/memory_logs.sh --no-monitor NAME LIMIT_S WORKTREE ARCHIVE_DIR -- command...
#
# --no-monitor is for the host self-test. A campaign run uses the monitor.
#
# Margin: the run does not start unless MemAvailable and free space on
# /dev/shm are each at least 4 GiB. One full-pipe hold writes about 700 MB.
# 4 GiB covers that hold, the monitor logs, and a second run's worth of room.
#
# If the copy or the checksum fails, the tmpfs files stay, results/ is put
# back, and the script exits 3.

set -u

MONITOR=1
if [ "${1:-}" = "--no-monitor" ]; then
  MONITOR=0
  shift
fi

NAME=${1:-}
LIMIT=${2:-}
WORKTREE=${3:-}
ARCHIVE=${4:-}
shift 4 || true
if [ "${1:-}" = "--" ]; then
  shift
fi
if [ -z "$NAME" ] || [ -z "$LIMIT" ] || [ -z "$WORKTREE" ] || [ -z "$ARCHIVE" ] || [ "$#" -lt 1 ]; then
  echo "usage: $0 [--no-monitor] NAME LIMIT_S WORKTREE ARCHIVE_DIR -- command..." >&2
  exit 1
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
MARGIN_KB=${MEMORY_LOG_MARGIN_KB:-4194304}
SHM_ROOT=${MEMORY_LOG_SHM:-/dev/shm/gputronic-memory-logs}
SHM="$SHM_ROOT/$NAME"
DEST="$ARCHIVE/${NAME}"

# Refuse before creating or changing anything if this run name is taken.
if [ -e "$DEST" ] || [ -L "$DEST" ]; then
  echo "MEMORY_LOG_STOP $NAME archive destination already exists: $DEST; choose another run name" >&2
  exit 2
fi
SAVED="$WORKTREE/results.memlog-saved"

mem_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
shm_kb=$(df -Pk /dev/shm | awk 'NR==2 {print $4}')
mkdir -p "$ARCHIVE"
{
  echo "name=$NAME"
  echo "mem_available_kb=$mem_kb"
  echo "shm_avail_kb=$shm_kb"
  echo "margin_kb=$MARGIN_KB"
  echo "worktree=$WORKTREE"
  echo "shm=$SHM"
} > "$ARCHIVE/${NAME}-space-before.txt"

if [ "$mem_kb" -lt "$MARGIN_KB" ] || [ "$shm_kb" -lt "$MARGIN_KB" ]; then
  echo "MEMORY_LOG_STOP $NAME mem_available_kb=$mem_kb shm_avail_kb=$shm_kb margin_kb=$MARGIN_KB" >&2
  exit 2
fi

if [ -e "$SHM" ]; then
  echo "MEMORY_LOG_STOP $NAME tmpfs directory already exists: $SHM" >&2
  exit 2
fi
if [ -e "$SAVED" ] || [ -L "$WORKTREE/results" ]; then
  echo "MEMORY_LOG_STOP $NAME results/ is already redirected" >&2
  exit 2
fi
if [ ! -d "$WORKTREE/results" ]; then
  echo "MEMORY_LOG_STOP $NAME missing $WORKTREE/results" >&2
  exit 2
fi

restore_results() {
  if [ -L "$WORKTREE/results" ]; then
    rm "$WORKTREE/results"
  fi
  if [ -d "$SAVED" ] && [ ! -e "$WORKTREE/results" ]; then
    mv "$SAVED" "$WORKTREE/results"
  fi
}

kill_tree() {
  local parent=$1 child
  for child in $(pgrep -P "$parent" 2>/dev/null); do
    kill_tree "$child"
  done
  kill -TERM "$parent" 2>/dev/null || true
}

finish_tee() {
  if [ -n "$TEE_PID" ]; then
    exec 1>&8 2>&9
    wait "$TEE_PID" 2>/dev/null || true
    TEE_PID=""
  fi
}

on_exit() {
  local status=$?
  trap - EXIT
  trap '' INT TERM
  if [ -n "$CHILD" ]; then
    kill_tree "$CHILD"
    wait "$CHILD" 2>/dev/null || true
    CHILD=""
  fi
  restore_results
  finish_tee
  if [ -d "$SHM" ]; then
    local partial="$ARCHIVE/${NAME}-interrupted"
    if [ -e "$partial" ] || [ -L "$partial" ] || ! mkdir "$partial"; then
      partial=$(mktemp -d "$ARCHIVE/${NAME}-interrupted.XXXXXX") || partial=""
    fi
    if [ -n "$partial" ]; then
      echo "UNVERIFIED: the run or its archive did not finish normally (exit $status). The tmpfs copy was kept at $SHM." > "$partial/UNVERIFIED.txt"
      if cp -a "$SHM/." "$partial/"; then
        echo "MEMORY_LOG_INTERRUPTED $NAME unverified copy at $partial; tmpfs kept at $SHM" >&2
      else
        echo "MEMORY_LOG_STOP $NAME interrupted copy failed; tmpfs kept at $SHM" >&2
      fi
    fi
  fi
  exit "$status"
}

CHILD=""
TEE_PID=""

mkdir -p "$SHM/results" "$SHM/monitor"
# Save the caller's output so the tee below can be closed and waited for.
exec 8>&1 9>&2
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Keep this script's own stdout and stderr on tmpfs for the run.
exec > >(tee "$SHM/monitor/${NAME}-memory-logs.txt") 2>&1
TEE_PID=$!
mv "$WORKTREE/results" "$SAVED"
ln -s "$SHM/results" "$WORKTREE/results"

rc=0
# Wait for a background job so INT and TERM are handled during the run.
# Start it with monitor mode so the command keeps its normal signals.
set -m
if [ "$MONITOR" -eq 1 ]; then
  (
    exec 8>&- 9>&-
    cd "$WORKTREE" || exit 1
    "$ROOT/scripts/campaign_monitor.sh" run "$NAME" "$LIMIT" "$SHM/monitor" -- "$@"
  ) &
else
  (
    exec 8>&- 9>&-
    cd "$WORKTREE" || exit 1
    timeout --signal=TERM --kill-after=8 "$LIMIT" "$@"
  ) > "$SHM/monitor/${NAME}.wrapper.txt" 2>&1 &
fi
CHILD=$!
set +m
wait "$CHILD"
rc=$?
CHILD=""

# Put the on-disk results directory back before the copy, so a failed copy
# does not leave the worktree pointed at tmpfs. The tmpfs files stay until
# the copy is verified.
restore_results
finish_tee

if ! mkdir "$DEST"; then
  echo "MEMORY_LOG_STOP $NAME cannot create archive destination: $DEST; tmpfs kept at $SHM" >&2
  exit 3
fi
if ! cp -a "$SHM/." "$DEST/"; then
  echo "MEMORY_LOG_STOP $NAME copy failed; tmpfs kept at $SHM" >&2
  exit 3
fi

if ! python3 - "$SHM" "$DEST" "$ARCHIVE/${NAME}-sha256.txt" <<'PY'
import hashlib, os, sys
src, dst, report = sys.argv[1], sys.argv[2], sys.argv[3]
def walk(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            out[rel] = (os.path.getsize(path), h.hexdigest())
    return out
left, right = walk(src), walk(dst)
lines = []
ok = left.keys() == right.keys()
for rel in sorted(set(left) | set(right)):
    a, b = left.get(rel), right.get(rel)
    if a != b:
        ok = False
        lines.append(f"MISMATCH {rel} src={a} dst={b}")
    else:
        lines.append(f"OK {a[0]} {a[1]} {rel}")
with open(report, "w") as f:
    f.write("\n".join(lines) + "\n")
    f.write("VERIFY_PASS\n" if ok else "VERIFY_FAIL\n")
sys.exit(0 if ok else 1)
PY
then
  echo "MEMORY_LOG_STOP $NAME checksum failed; tmpfs kept at $SHM" >&2
  exit 3
fi

rm -rf "$SHM"

# One summary row per finished run, kept with the archives.
python3 - "$NAME" "$ARCHIVE" "$DEST" "$rc" "$@" <<'PY'
import os, sys
name, archive, dest, rc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
cmd = sys.argv[5:]
summary = os.path.join(archive, "campaign-summary.tsv")
header = [
    "name", "rc", "command", "switches", "rate_ref",
    "display_before", "display_after", "idle_link_before", "idle_link_after",
    "aer_before", "aer_after", "temp_before", "temp_after", "temp_peak",
    "load_samples", "governor",
]

def field(line, key):
    token = key + "="
    for part in line.split():
        if part.startswith(token):
            return part[len(token):]
    return "na"

def snapshot(label):
    path = os.path.join(dest, "monitor", "link-counts.log")
    if not os.path.isfile(path):
        return {}
    got = {}
    with open(path) as f:
        for line in f:
            if f"label={label}" in line:
                got = {
                    "display": field(line, "display"),
                    "link": field(line, "gen") + "x" + field(line, "width"),
                    "aer": field(line, "aer"),
                    "temp": field(line, "temp"),
                    "governor": field(line, "governor"),
                }
    return got

rate_ref = "na"
wrapper = os.path.join(dest, "monitor", name + ".wrapper.txt")
if os.path.isfile(wrapper):
    with open(wrapper, errors="replace") as f:
        for line in f:
            if "rate_ref=" in line and "[CAL]" in line:
                rate_ref = line.split("rate_ref=", 1)[1].split()[0]
                break

before = snapshot("before-" + name)
after = snapshot("after-" + name)
peak = "na"
samples = []
link = os.path.join(dest, "monitor", name + "-link-10s.log")
if os.path.isfile(link):
    rows = []
    with open(link) as f:
        for line in f:
            parts = line.split()
            # clocks line is three tokens, then the csv sample
            if len(parts) < 4:
                continue
            sample = " ".join(parts[3:])
            rows.append(sample)
            temp = sample.split(",")[0].strip()
            if temp.isdigit():
                peak = temp if peak == "na" else str(max(int(peak), int(temp)))
    if rows:
        picks = [rows[0]]
        if len(rows) > 2:
            picks.append(rows[len(rows) // 2])
        if len(rows) > 1:
            picks.append(rows[-1])
        samples = picks

switches = []
for key in sorted(os.environ):
    if key.startswith("GPUTRONIC_"):
        switches.append(key + "=" + os.environ[key])
gov = before.get("governor") or after.get("governor") or "na"
if gov == "na":
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        gov = "na"

row = [
    name, rc, " ".join(cmd), ";".join(switches) if switches else "none", rate_ref,
    before.get("display", "na"), after.get("display", "na"),
    before.get("link", "na"), after.get("link", "na"),
    before.get("aer", "na"), after.get("aer", "na"),
    before.get("temp", "na"), after.get("temp", "na"), peak,
    " | ".join(samples) if samples else "na",
    gov,
]
new = not os.path.exists(summary)
with open(summary, "a") as f:
    if new:
        f.write("\t".join(header) + "\n")
    f.write("\t".join(row) + "\n")
print("SUMMARY_ROW", name, summary)
PY

echo "MEMORY_LOG_OK $NAME rc=$rc archive=$DEST"
exit "$rc"
