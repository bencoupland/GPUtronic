#!/bin/bash
# Twenty-first pass: fixed-count rate-window sweep, then held-count load steps.
# Open loop. The law does not move the count. Kp, Ki, the deadband, and the
# clamp stay as compiled. Shed blocks spin. No idle-exit, no quiet idle, no
# display blanking, no PM sampling.
#
# Plant: accumulator 32, 512 rounds, 512 threads, launch 82, floor 2.
# Pulse batch stays 1 ms and the control-word cache stays 1 ms, because
# turning either off left this plant. The 500 us window is read through that
# 1 ms publish. Trace bins are 100 us. The 10 us control-thread file is off.
#
# Counts: 82, and round(n_ff) for target 1.5 on that run (GPUTRONIC_HOLD_NFF).
# Holds are 15 s after calibration. Load steps use confirm.sched (75 s).
# Five repeats, interleaved. Nothing is deleted after it runs.

set -u
set -o pipefail

WT="/tmp/gputronic-twenty-first"
GOLD="$WT/build/gputronic_gold"
ROOT="/media/dad/1TB HDD/GPUtronic-logs/2026-12-01_twenty-first-pass"
SCHED_SRC="/media/dad/1TB HDD/GPUtronic-logs/2026-10-18_fifteenth-pass/sched/confirm.sched"
LOG="$ROOT/campaign.log"

windows=(500 1000 2000 4000 8000)

mkdir -p "$ROOT"
exec 9>"$ROOT/campaign.lock"
if ! flock -n 9; then
    echo "twenty-first campaign already running" >&2
    exit 1
fi
echo $$ > "$ROOT/campaign.pid"

say() { echo "$*" | tee -a "$LOG"; }

gpu_temp() {
    nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]'
}

gpu_snap() {
    nvidia-smi --query-gpu=timestamp,driver_version,name,temperature.gpu,power.draw,clocks.sm,clocks.max.sm,clocks.mem,clocks_event_reasons.active,display_active,utilization.gpu,pstate,pcie.link.gen.current,pcie.link.width.current,power.limit --format=csv > "$1" 2>/dev/null || true
}

wait_cool() {
    local limit="$1" maxwait="$2" t0 now t
    t0=$(date +%s)
    while true; do
        t=$(gpu_temp || true)
        if [ -z "$t" ]; then
            say "TEMP unknown; continuing"
            return 0
        fi
        if [ "$t" -le "$limit" ]; then
            return 0
        fi
        now=$(date +%s)
        if [ $((now - t0)) -ge "$maxwait" ]; then
            say "TEMP still ${t}C after ${maxwait}s"
            return 1
        fi
        sleep 5
    done
}

plant_env() {
    export GPUTRONIC_PEAK_ACC=32
    export GPUTRONIC_PEAK_ROUNDS=512
    export GPUTRONIC_THREADS=512
    export GPUTRONIC_WORK_LOAD=1
    export GPUTRONIC_PULSE_LOCAL=1
    export GPUTRONIC_CTRL_CACHE=1
    export GPUTRONIC_TRACE_BIN_US=100
    export GPUTRONIC_NO_CSV=1
    export GPUTRONIC_TARGET_Z=1.5
    unset GPUTRONIC_IDLE_EXIT || true
    unset GPUTRONIC_IDLE_QUIET || true
    unset GPUTRONIC_IDLE_WORK || true
    unset GPUTRONIC_RELAUNCH || true
    unset GPUTRONIC_ICLAMP_SMS || true
    unset GPUTRONIC_GUEST_BLOCKS || true
    unset GPUTRONIC_SM_ACCUM || true
    unset GPUTRONIC_SM_ACCUM_SM || true
    unset GPUTRONIC_OPEN_SCHED || true
    unset GPUTRONIC_HOLD_NFF || true
    unset GPUTRONIC_STEP_AT_MS || true
    unset GPUTRONIC_STEP_SMS || true
    unset GPUTRONIC_CTRL_CACHE_US || true
}

# One run. Echoes nothing on success. Return 0 ok, 1 failed, 2 thermal stop.
run_one() {
    local name="$1" mode="$2" win="$3" seconds="$4"
    local dir="$ROOT/$name" csv_rel timeout_s gold dmon rc thermal t rows
    mkdir -p "$dir"
    plant_env
    export GPUTRONIC_RATE_WIN_US="$win"
    case "$mode" in
        hold-nff)
            export GPUTRONIC_HOLD_NFF=1
            csv_rel="results/gputronic_gold_fullwidth_10ms.csv"
            timeout_s=90
            ;;
        hold-82)
            csv_rel="results/gputronic_gold_noise.csv"
            timeout_s=90
            ;;
        step)
            export GPUTRONIC_HOLD_NFF=1
            export GPUTRONIC_OPEN_SCHED="$ROOT/confirm.sched"
            csv_rel="results/gputronic_gold_fullwidth_10ms.csv"
            timeout_s=150
            ;;
        *)
            say "BAD mode $mode"
            return 1
            ;;
    esac

    if pgrep -x gputronic_gold >/dev/null 2>&1; then
        say "RUN_FAIL $name another gputronic_gold is running"
        return 1
    fi
    if ! wait_cool 72 180; then
        t=$(gpu_temp || echo "?")
        if [ "$t" != "?" ] && [ "$t" -ge 78 ]; then
            say "RUN_FAIL $name too hot to start (${t}C)"
            return 1
        fi
    fi

    gpu_snap "$dir/gpu-start.csv"
    say "RUN_START $(date -Iseconds) $name mode=$mode win=$win seconds=$seconds"
    nvidia-smi dmon -s pucvt -d 1 > "$dir/dmon.txt" 2>/dev/null &
    dmon=$!
    rm -f "$WT/$csv_rel" "$WT/results/gputronic_gold_fullwidth.csv"

    (
        cd "$WT" || exit 97
        if [ "$mode" = hold-82 ]; then
            exec stdbuf -oL -eL timeout -k 5 "$timeout_s" "$GOLD" noise 82 "$seconds"
        else
            exec stdbuf -oL -eL timeout -k 5 "$timeout_s" "$GOLD" fullwidth "$seconds"
        fi
    ) > "$dir/stdout.txt" 2>&1 &
    gold=$!

    # The watcher is a second process so this shell can wait(1) the run.
    # Waiting here reaps it; polling kill -0 on an unreaped child would spin.
    rm -f "$dir/thermal.flag"
    (
        while kill -0 "$gold" 2>/dev/null; do
            t=$(gpu_temp || true)
            if [ -n "${t:-}" ] && [ "$t" -ge 83 ]; then
                echo "$t" > "$dir/thermal.flag"
                kill -TERM "$gold" 2>/dev/null || true
                sleep 2
                kill -KILL "$gold" 2>/dev/null || true
                exit 0
            fi
            sleep 2
        done
    ) &
    watcher=$!
    rc=0
    wait "$gold" || rc=$?
    wait "$watcher" 2>/dev/null || true
    thermal=0
    if [ -f "$dir/thermal.flag" ]; then
        thermal=1
        t=$(cat "$dir/thermal.flag")
        say "THERMAL_STOP $(date -Iseconds) $name ${t}C"
    fi
    kill "$dmon" 2>/dev/null || true
    sleep 1
    kill -KILL "$dmon" 2>/dev/null || true
    wait "$dmon" 2>/dev/null || true
    gpu_snap "$dir/gpu-end.csv"

    if [ -f "$WT/$csv_rel" ]; then
        mv "$WT/$csv_rel" "$dir/trace.csv"
    fi
    rm -f "$WT/results/gputronic_gold_fullwidth.csv" "$WT/results/gputronic_gold.csv"
    rows=0
    if [ -f "$dir/trace.csv" ]; then
        rows=$(wc -l < "$dir/trace.csv")
    fi
    say "RUN_END $(date -Iseconds) $name rc=$rc thermal=$thermal rows=$rows"
    if [ "$thermal" -eq 1 ]; then
        return 2
    fi
    if [ "$rc" -ne 0 ] || [ "$rows" -lt 100 ]; then
        return 1
    fi
    return 0
}

if [ "${1:-}" = "dry" ]; then
    echo "dry schedule"
    for r in 0 1 2 3 4; do
        for i in 0 1 2 3 4 5 6 7 8 9; do
            w=${windows[$(( (i + r) % 5 ))]}
            if [ $(( (i + r) % 2 )) -eq 0 ]; then c=nff; else c=82; fi
            printf 'hold r=%s w=%s c=%s\n' "$r" "$w" "$c"
        done
    done
    for r in 0 1 2 3 4; do
        for i in 0 1 2 3 4; do
            w=${windows[$(( (i + r * 2) % 5 ))]}
            printf 'step r=%s w=%s\n' "$r" "$w"
        done
    done
    exit 0
fi

if [ ! -x "$GOLD" ]; then
    say "TWENTY-FIRST FAILED missing $GOLD"
    exit 1
fi
cp "$SCHED_SRC" "$ROOT/confirm.sched"
sha256sum "$ROOT/confirm.sched" | tee "$ROOT/confirm.sched.sha256" | tee -a "$LOG"
{
    echo "driver and bus at start"
    nvidia-smi --query-gpu=driver_version,name,vbios_version,temperature.gpu,power.draw,clocks.sm,clocks.max.sm,power.limit,pcie.link.gen.current,pcie.link.width.current,display_active --format=csv
    echo "module $(cat /proc/driver/nvidia/version | head -1)"
    uname -r
} > "$ROOT/driver.txt" 2>&1 || true
cat "$ROOT/driver.txt" >> "$LOG"

say "TWENTY-FIRST START $(date -Iseconds)"
consecutive=0
thermals=0
holds_ok=0
steps_ok=0

for r in 0 1 2 3 4; do
    for i in 0 1 2 3 4 5 6 7 8 9; do
        w=${windows[$(( (i + r) % 5 ))]}
        if [ $(( (i + r) % 2 )) -eq 0 ]; then
            c=nff
            mode=hold-nff
        else
            c=82
            mode=hold-82
        fi
        name=$(printf 'hold-r%d-w%04d-%s' "$r" "$w" "$c")
        if run_one "$name" "$mode" "$w" 15; then
            consecutive=0
            holds_ok=$((holds_ok + 1))
        else
            rc=$?
            consecutive=$((consecutive + 1))
            if [ "$rc" -eq 2 ]; then thermals=$((thermals + 1)); fi
        fi
        if [ "$thermals" -ge 2 ] || [ "$consecutive" -ge 2 ]; then
            say "TWENTY-FIRST FAILED holds_ok=$holds_ok consecutive=$consecutive thermals=$thermals"
            exit 1
        fi
    done
done

for r in 0 1 2 3 4; do
    for i in 0 1 2 3 4; do
        w=${windows[$(( (i + r * 2) % 5 ))]}
        name=$(printf 'step-r%d-w%04d' "$r" "$w")
        if run_one "$name" step "$w" 75; then
            consecutive=0
            steps_ok=$((steps_ok + 1))
        else
            rc=$?
            consecutive=$((consecutive + 1))
            if [ "$rc" -eq 2 ]; then thermals=$((thermals + 1)); fi
        fi
        if [ "$thermals" -ge 2 ] || [ "$consecutive" -ge 2 ]; then
            say "TWENTY-FIRST FAILED steps_ok=$steps_ok consecutive=$consecutive thermals=$thermals"
            exit 1
        fi
    done
done

say "TWENTY-FIRST DONE holds_ok=$holds_ok steps_ok=$steps_ok $(date -Iseconds)"
exit 0
