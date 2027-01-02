#!/usr/bin/env bash
# Lighter campaign monitoring for a GPU run.
#
# What it checks, and how often:
#   Before and after the run, once each:
#     driver match, readable temperature, nvidia-smi ERR!,
#     GPU Xid, GSP heartbeat loss, CmpltTO, uncorrectable AER,
#     display_active, idle link speed, replay counts, AER line count.
#     The journal scan and the full nvidia-smi dump happen only here,
#     while the control loop is not running.
#   During the run:
#     temperature every 1 s, through scripts/gpu_guard.sh.
#     link speed, width, display_active, graphics and memory clocks,
#     P-state, and power every 10 s, query-gpu only.
#     no journal scan and no full nvidia-smi dump.
#   After the run:
#     the kernel journal for the run window is written out, so AER and
#     Xid lines can be read against the same wall clock as the other logs.
#
# Why this rate is light enough: Pass 51 Hold B used the 1 Hz temperature
# guard and a 10 s link sample, with the once-a-second journal scan and
# full nvidia-smi dump turned off. That hold's longest control tick was
# 1,850 us. The Pass 50 in-run watch, which scanned the journal and dumped
# full nvidia-smi every second, printed stalls from 25.5 ms to 230.8 ms.
#
# Clocks: every monitor line carries CLOCK_REALTIME (wall) and
# CLOCK_MONOTONIC, plus offset_s = realtime - monotonic. Gold prints the
# same pair on [CLOCK] at start and stop, and on [STALL]. The kernel
# journal is wall clock. A stall's mono time plus the recorded offset
# places it against the journal.
#
# Usage:
#   scripts/campaign_monitor.sh clocks
#   scripts/campaign_monitor.sh snapshot LABEL LOGDIR
#   scripts/campaign_monitor.sh run NAME LIMIT_S LOGDIR -- command...
#
# gpu_guard stays in force: 83 C, unreadable temperature, driver mismatch.
# Correctable AER and replay counts are logged. They do not stop a run.

set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/gpu_guard.sh
source "$ROOT/scripts/gpu_guard.sh"

LIMIT_C=${GPU_GUARD_LIMIT_C:-83}
LINK_S=${CAMPAIGN_LINK_S:-10}

clocks_line() {
  python3 - <<'PY'
import ctypes, ctypes.util, time
libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
class Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]
def read(clk):
    ts = Timespec()
    if libc.clock_gettime(clk, ctypes.byref(ts)) != 0:
        raise OSError(ctypes.get_errno(), "clock_gettime")
    return ts.tv_sec + ts.tv_nsec * 1e-9
wall = read(0)   # CLOCK_REALTIME
mono = read(1)   # CLOCK_MONOTONIC
print(f"wall={wall:.6f} mono={mono:.6f} offset_s={wall-mono:.6f}")
PY
}

note() {
  local log=$1
  shift
  printf '%s %s\n' "$(clocks_line)" "$*" >> "$log"
}

smi_query() {
  nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -n 1 | sed 's/^[[:space:]]*//;s/[[:space:]]*$//'
}

journal_hits() {
  journalctl -b -k --no-pager 2>/dev/null | grep -E "NVRM: Xid|CmpltTO|Heartbeat timed out|GPU Reset Required|fallen off the bus|AER: Uncorrectable|severity=Uncorrectable" || true
}

count_journal() {
  journalctl -b -k --no-pager 2>/dev/null | grep -c "$1" || true
}

fault_snapshot() {
  local label=$1
  local logdir=$2
  local events="$logdir/${label}-events.log"
  local snap="$logdir/link-counts.log"
  local hits smi temp gen width display replay roll aer xid cmpl uncorr hb err
  mkdir -p "$logdir"
  : >> "$events"
  note "$events" "snapshot_start $label"
  if ! gpu_guard_driver_check; then
    echo "FAULT_STOP driver mismatch $label" | tee -a "$logdir/STOPPED.txt"
    note "$events" "snapshot_end fail driver"
    return 1
  fi
  note "$events" "journal_full_start"
  hits=$(journal_hits)
  note "$events" "journal_full_end"
  note "$events" "nvidia_smi_full_start"
  smi=$(nvidia-smi 2>/dev/null || true)
  note "$events" "nvidia_smi_full_end"
  temp=$(smi_query temperature.gpu)
  gen=$(smi_query pcie.link.gen.current)
  width=$(smi_query pcie.link.width.current)
  display=$(smi_query display_active)
  gfx=$(smi_query clocks.current.graphics)
  memclk=$(smi_query clocks.current.memory)
  pstate=$(smi_query pstate)
  power=$(smi_query power.draw)
  governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo na)
  replay=$(nvidia-smi -q 2>/dev/null | awk '/Replays Since Reset/{print $NF; exit}')
  roll=$(nvidia-smi -q 2>/dev/null | awk '/Replay Number Rollovers/{print $NF; exit}')
  aer=$(count_journal "AER:")
  xid=$(count_journal "NVRM: Xid")
  cmpl=$(count_journal "CmpltTO")
  uncorr=$(count_journal "Uncorrectable")
  hb=$(count_journal "Heartbeat timed out")
  err=$(printf '%s\n' "$smi" | grep -c "ERR!" || true)
  printf '%s label=%s temp=%s gen=%s width=%s display=%s gfx_mhz=%s mem_mhz=%s pstate=%s power_w=%s governor=%s replay=%s roll=%s aer=%s xid=%s cmpltto=%s uncorr=%s heartbeat=%s errbang=%s %s\n' \
    "$(date -Iseconds)" "$label" "${temp:-unreadable}" "${gen:-na}" "${width:-na}" "${display:-na}" \
    "${gfx:-na}" "${memclk:-na}" "${pstate:-na}" "${power:-na}" "${governor:-na}" \
    "${replay:-na}" "${roll:-na}" "$aer" "$xid" "$cmpl" "$uncorr" "$hb" "$err" "$(clocks_line)" | tee -a "$snap"
  if [ -n "$hits" ]; then
    echo "FAULT_STOP $(date -Iseconds) $label" | tee -a "$logdir/STOPPED.txt"
    printf '%s\n' "$hits" | tee -a "$logdir/STOPPED.txt"
    note "$events" "snapshot_end fail hits"
    return 1
  fi
  if printf '%s\n' "$smi" | grep -q "ERR!"; then
    echo "FAULT_STOP nvidia-smi ERR $label $(date -Iseconds)" | tee -a "$logdir/STOPPED.txt"
    note "$events" "snapshot_end fail err"
    return 1
  fi
  if ! [[ "$temp" =~ ^[0-9]+$ ]]; then
    echo "FAULT_STOP unreadable temperature $label temp=$temp $(date -Iseconds)" | tee -a "$logdir/STOPPED.txt"
    note "$events" "snapshot_end fail temp"
    return 1
  fi
  if [ "$temp" -ge "$LIMIT_C" ]; then
    echo "FAULT_STOP GPU ${temp}C $label $(date -Iseconds)" | tee -a "$logdir/STOPPED.txt"
    note "$events" "snapshot_end fail hot"
    return 1
  fi
  note "$events" "snapshot_end ok temp=$temp display=$display gen=$gen"
  return 0
}

dump_journal() {
  local name=$1
  local logdir=$2
  local start end
  start=$(sed -n 's/.*wall=\([0-9.][0-9.]*\).*/\1/p' "$logdir/${name}.t_start")
  end=$(sed -n 's/.*wall=\([0-9.][0-9.]*\).*/\1/p' "$logdir/${name}.t_end")
  python3 - "$start" "$end" "$logdir/${name}-kernel.journal.txt" <<'PY'
import subprocess, sys
start = float(sys.argv[1]) - 2.0
end = float(sys.argv[2]) + 2.0
out = sys.argv[3]
cmd = [
    "journalctl", "-k", "-o", "short-precise", "--no-pager",
    "--since", f"@{start:.6f}",
    "--until", f"@{end:.6f}",
]
with open(out, "w") as f:
    subprocess.check_call(cmd, stdout=f)
print(out)
PY
}

run_monitored() {
  local name=$1
  local limit=$2
  local logdir=$3
  shift 3
  if [ "${1:-}" = "--" ]; then
    shift
  fi
  if [ "$#" -lt 1 ]; then
    echo "campaign_monitor.sh run needs a command" >&2
    return 1
  fi
  mkdir -p "$logdir"
  local events="$logdir/${name}-events.log"
  local linklog="$logdir/${name}-link-10s.log"
  local campaign="$logdir/campaign.log"
  : > "$events"
  : > "$linklog"
  fault_snapshot "before-$name" "$logdir" || return 1
  printf '%s\n' "$(clocks_line)" > "$logdir/${name}.t_start"
  echo "RUN_START $name $(date -Iseconds) $(clocks_line)" | tee -a "$campaign"

  local link_pid="" temp_pid="" pid rc=0 wrc=0
  (
    while true; do
      sample=$(nvidia-smi --query-gpu=temperature.gpu,pcie.link.gen.current,pcie.link.width.current,display_active,clocks.current.graphics,clocks.current.memory,pstate,power.draw --format=csv,noheader,nounits 2>/dev/null || echo unreadable)
      printf '%s %s\n' "$(clocks_line)" "$sample" >> "$linklog"
      note "$events" "link_sample $sample"
      sleep "$LINK_S"
    done
  ) &
  link_pid=$!

  timeout --signal=TERM --kill-after=8 "$limit" "$@" > "$logdir/${name}.wrapper.txt" 2>&1 &
  pid=$!
  (
    while kill -0 "$pid" 2>/dev/null; do
      if ! temp=$(gpu_guard_read_temp); then
        note "$events" "temp_unreadable"
        echo "STOPPED unreadable temperature during $name" | tee "$logdir/STOPPED.txt"
        gpu_guard_kill_job "$pid"
        exit 1
      fi
      note "$events" "temp temp=$temp"
      if [ "$temp" -ge "$LIMIT_C" ]; then
        echo "STOPPED GPU ${temp}C during $name" | tee "$logdir/STOPPED.txt"
        gpu_guard_kill_job "$pid"
        exit 1
      fi
      sleep 1
    done
    exit 0
  ) &
  temp_pid=$!

  wait "$pid"
  rc=$?
  wait "$temp_pid"
  wrc=$?
  kill "$link_pid" 2>/dev/null || true
  wait "$link_pid" 2>/dev/null || true

  printf '%s\n' "$(clocks_line)" > "$logdir/${name}.t_end"
  echo "RUN_END $name rc=$rc $(date -Iseconds) $(clocks_line)" | tee -a "$campaign"
  dump_journal "$name" "$logdir" || true
  if ! fault_snapshot "after-$name" "$logdir"; then
    echo "CAMPAIGN_FAILED $name gpu fault" | tee -a "$campaign"
    return 1
  fi
  if [ "$wrc" -ne 0 ]; then
    echo "CAMPAIGN_FAILED $name guard" | tee -a "$campaign"
    return 1
  fi
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    echo "CAMPAIGN_FAILED $name hang rc=$rc" | tee -a "$campaign"
    echo "FAULT_STOP hang $name rc=$rc $(date -Iseconds)" | tee -a "$logdir/STOPPED.txt"
    return 1
  fi
  if [ "$rc" -ne 0 ]; then
    echo "RUN_NONZERO $name rc=$rc" | tee -a "$campaign"
  fi
  return "$rc"
}

cmd=${1:-}
shift || true
case "$cmd" in
  clocks)
    clocks_line
    ;;
  snapshot)
    fault_snapshot "${1:-}" "${2:-}"
    ;;
  run)
    run_monitored "$@"
    ;;
  *)
    echo "usage: $0 clocks|snapshot LABEL LOGDIR|run NAME LIMIT_S LOGDIR -- command..." >&2
    exit 1
    ;;
esac
