#!/usr/bin/env bash
# Fail-closed GPU temperature stop and driver-match check.
#
# Source this file from a campaign script, or run it:
#   scripts/gpu_guard.sh driver-check
#   scripts/gpu_guard.sh temp
#   scripts/gpu_guard.sh once
#   scripts/gpu_guard.sh watch PID
#   scripts/gpu_guard.sh run -- command...
#
# GPU_GUARD_NVIDIA_SMI overrides the nvidia-smi binary, for a stub proof.
# GPU_GUARD_PROC_VERSION overrides /proc/driver/nvidia/version.
# GPU_GUARD_LIMIT_C overrides the 83 C stop.

GPU_GUARD_LIMIT_C=${GPU_GUARD_LIMIT_C:-83}
GPU_GUARD_NVIDIA_SMI=${GPU_GUARD_NVIDIA_SMI:-nvidia-smi}
GPU_GUARD_PROC_VERSION=${GPU_GUARD_PROC_VERSION:-/proc/driver/nvidia/version}

gpu_guard_say() {
  printf '[GUARD] %s\n' "$*" >&2
}

gpu_guard_trim() {
  local s=$1
  s=${s#"${s%%[![:space:]]*}"}
  s=${s%"${s##*[![:space:]]}"}
  printf '%s' "$s"
}

gpu_guard_smi() {
  "$GPU_GUARD_NVIDIA_SMI" "$@"
}

gpu_guard_kernel_version() {
  local line ver
  if [ ! -r "$GPU_GUARD_PROC_VERSION" ]; then
    gpu_guard_say "cannot read loaded kernel module version from $GPU_GUARD_PROC_VERSION"
    return 1
  fi
  line=$(head -n 1 "$GPU_GUARD_PROC_VERSION")
  ver=$(printf '%s\n' "$line" | awk '{
    for (i = 1; i <= NF; i++) {
      if ($i ~ /^[0-9]+\.[0-9]+/) { print $i; exit }
    }
  }')
  ver=$(gpu_guard_trim "$ver")
  if [ -z "$ver" ]; then
    gpu_guard_say "loaded kernel module version is unreadable: $line"
    return 1
  fi
  printf '%s' "$ver"
}

gpu_guard_userspace_version() {
  local out rc ver
  out=$(gpu_guard_smi --query-gpu=driver_version --format=csv,noheader 2>&1)
  rc=$?
  ver=$(gpu_guard_trim "$(printf '%s\n' "$out" | head -n 1)")
  if [ "$rc" -ne 0 ] || [ -z "$ver" ] || ! [[ "$ver" =~ ^[0-9]+\.[0-9]+ ]]; then
    gpu_guard_say "userspace driver version is unreadable: ${ver:-empty}"
    return 1
  fi
  printf '%s' "$ver"
}

gpu_guard_driver_check() {
  local kernel userspace
  kernel=$(gpu_guard_kernel_version) || return 1
  userspace=$(gpu_guard_userspace_version) || return 1
  if [ "$kernel" != "$userspace" ]; then
    gpu_guard_say "driver mismatch: kernel $kernel userspace $userspace; refusing to start"
    return 1
  fi
  gpu_guard_say "driver kernel=$kernel userspace=$userspace"
  return 0
}

gpu_guard_read_temp() {
  local out rc temp
  out=$(gpu_guard_smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>&1)
  rc=$?
  temp=$(gpu_guard_trim "$(printf '%s\n' "$out" | head -n 1)")
  if [ "$rc" -ne 0 ]; then
    gpu_guard_say "temperature unreadable: ${temp:-empty}"
    return 1
  fi
  if [ -z "$temp" ] || ! [[ "$temp" =~ ^[0-9]+$ ]]; then
    gpu_guard_say "temperature unreadable: ${temp:-empty}"
    return 1
  fi
  printf '%s' "$temp"
}

gpu_guard_assert_temp() {
  local temp
  temp=$(gpu_guard_read_temp) || return 1
  if [ "$temp" -ge "$GPU_GUARD_LIMIT_C" ]; then
    gpu_guard_say "temperature=${temp} C >= ${GPU_GUARD_LIMIT_C} C; stopping"
    return 1
  fi
  gpu_guard_say "temperature=${temp} C limit=${GPU_GUARD_LIMIT_C}"
  return 0
}

gpu_guard_kill_job() {
  local pid=$1
  local child
  if [ -z "$pid" ]; then
    return 0
  fi
  for child in $(pgrep -P "$pid" 2>/dev/null); do
    gpu_guard_kill_job "$child"
  done
  kill -TERM "$pid" 2>/dev/null || true
  sleep 2
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

gpu_guard_watch_pid() {
  local pid=$1
  local temp
  if [ -z "$pid" ]; then
    gpu_guard_say "watch needs a pid"
    return 1
  fi
  while kill -0 "$pid" 2>/dev/null; do
    if ! temp=$(gpu_guard_read_temp); then
      gpu_guard_say "stopping pid $pid because the temperature reading failed"
      gpu_guard_kill_job "$pid"
      return 1
    fi
    if [ "$temp" -ge "$GPU_GUARD_LIMIT_C" ]; then
      gpu_guard_say "temperature=${temp} C >= ${GPU_GUARD_LIMIT_C} C; stopping pid $pid"
      gpu_guard_kill_job "$pid"
      return 1
    fi
    sleep 1
  done
  return 0
}

gpu_guard_run() {
  local pid rc
  gpu_guard_driver_check || return 1
  gpu_guard_assert_temp || return 1
  "$@" &
  pid=$!
  if ! gpu_guard_watch_pid "$pid"; then
    wait "$pid" 2>/dev/null || true
    return 1
  fi
  wait "$pid"
  rc=$?
  return "$rc"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  set -u
  cmd=${1:-}
  shift || true
  case "$cmd" in
    driver-check)
      gpu_guard_driver_check
      ;;
    temp)
      gpu_guard_read_temp
      printf '\n'
      ;;
    once)
      gpu_guard_driver_check && gpu_guard_assert_temp
      ;;
    watch)
      gpu_guard_watch_pid "${1:-}"
      ;;
    run)
      if [ "${1:-}" = "--" ]; then
        shift
      fi
      if [ "$#" -lt 1 ]; then
        gpu_guard_say "run needs a command"
        exit 1
      fi
      gpu_guard_run "$@"
      ;;
    *)
      gpu_guard_say "usage: $0 driver-check|temp|once|watch PID|run -- command..."
      exit 1
      ;;
  esac
fi
